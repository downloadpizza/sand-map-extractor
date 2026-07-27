#!/usr/bin/env python3
"""Stage B: export each location to a single binary glTF (.glb.gz) for the web viewer.

  * BASE mesh  — non-interactable instances (terrain/hull/deck/props) merged, one mesh per Unity
                 material id, QEM-decimated per-view.
  * SAND       — the ground surface from heightmap.py (welded to a shared indexed mesh).
  * PROC       — spline floors/walls/fences from proc.py.
  * OBJECT     — one node per interactable instance, real resolved model, tinted by category,
                 node.extras = {t:label, c:cat, b:bp}.
  * MARKER     — interactables with no mesh get a per-category octahedron.

Unity (LH) -> glTF (RH): negate X, reverse winding, recompute smooth normals. Ported from
island_glb.py; the Glb writer and all geometry math are verbatim, the bake loop is batched and
writes .glb.gz directly (no intermediate uncompressed .glb).
"""
import os
import json
import struct
import gzip
import numpy as np

from . import objects as IO
from .config import build_view_map
from .geometry import prefab_meshes, parse_obj_submeshes

GEO_BUNDLES = ["geometry_assets_all.bundle", "views_assets_all.bundle", "walker_assets_all.bundle",
               "DEDUP"]      # Addressables dedup bundle, resolved by glob (hash changes per build)
EPB_BUNDLES = ["epb_assets_all.bundle", "env_epb_assets_all.bundle", "sand_monoscripts.bundle"]

# unit octahedron (radius 1) for spawn-point markers
_OCT_V = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
_OCT_F = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
                   [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], np.int64)


def to_gltf(V):
    """Unity (LH) -> glTF (RH): negate X. (Winding handled by caller per-mesh.)"""
    out = V.copy()
    out[:, 0] = -out[:, 0]
    return out


# Unity->glTF for a TRANSFORM rather than points: conjugate by the X-negation, C @ M @ C.
_C3 = np.diag([-1.0, 1.0, 1.0])


def decompose_trs(A, t):
    """3x3 linear part + translation -> (translation, quaternion xyzw, scale, shear_residual).

    EXT_mesh_gpu_instancing stores TRS per instance, not a free matrix, so anything with shear
    cannot be represented. Returns the orthonormality residual so the caller can report how
    much error it is accepting; measured over both shipped locations it is <2e-4 for all but
    two instances, i.e. numerical noise rather than authored shear.
    """
    s = np.linalg.norm(A, axis=0)
    s = np.where(s < 1e-12, 1e-12, s)
    R = A / s
    resid = float(np.abs(R.T @ R - np.eye(3)).max())
    if np.linalg.det(R) < 0:            # mirrored: fold the flip into the scale
        R = R.copy()
        R[:, 0] = -R[:, 0]
        s = s.copy()
        s[0] = -s[0]
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        w = np.sqrt(1.0 + tr) * 0.5
        k = 0.25 / w
        q = np.array([(R[2, 1] - R[1, 2]) * k, (R[0, 2] - R[2, 0]) * k,
                      (R[1, 0] - R[0, 1]) * k, w])
    else:                                # pick the largest diagonal for numerical stability
        i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        j, k_ = (i + 1) % 3, (i + 2) % 3
        d = np.sqrt(max(1e-12, 1.0 + R[i, i] - R[j, j] - R[k_, k_])) * 2.0
        q = np.zeros(4)
        q[3] = (R[k_, j] - R[j, k_]) / d
        q[i] = 0.25 * d
        q[j] = (R[j, i] + R[i, j]) / d
        q[k_] = (R[k_, i] + R[i, k_]) / d
    n = np.linalg.norm(q)
    return t, (q / n if n else np.array([0.0, 0.0, 0.0, 1.0])), s, resid


def weld(V, F, decimals=5):
    """Merge coincident vertices by rounded position and remap faces.

    Unity's OBJ export (via parse_obj_submeshes) splits vertices at UV/smoothing/submesh
    seams, so a single flat panel arrives as several patches that only *look* joined —
    coincident in space, distinct indices. QEM reads every such seam as an open boundary
    and, with no border lock, collapses those free edges independently, tearing holes in
    the panel. Welding turns the fake seams into genuine interior edges before decimation.
    Degenerate faces (two corners collapsing onto one welded vertex) are dropped.
    """
    key = np.round(V, decimals)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()                                  # numpy 2.0 returns inverse with a trailing axis
    Vw = V[np.unique(inv, return_index=True)[1]]      # keep one original position per weld group
    Fw = inv[F]
    Fw = Fw[(Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])]
    return Vw.astype(V.dtype), Fw.astype(F.dtype)


def qem_decimate(V, F, reduce):
    """Collapse F to (1-reduce) of its triangles WITHOUT eroding the mesh outline.

    fast_simplification has no border lock (it rejects lock_boundary/preserve_boundary), so
    to hit a fixed quota it eventually spends its budget on open boundary edges. Measured over
    28 real submeshes at reduce=0.8 it retained only 24% of boundary edges -- 3% on a railing,
    18% on a floor. That erosion IS the "floors look eaten" bug: a floor panel's outline is
    boundary edges. pyfqmr's preserve_border pins those vertices; the same 28 meshes keep 100%
    of their boundary, at 57% reduction instead of 75%.

    The weld above is what makes this work: Unity's OBJ export splits vertices at UV/submesh
    seams, and unwelded those fake seams read as boundary too -- locking them would block
    nearly all decimation. Welding first leaves only genuine outlines pinned.
    """
    import pyfqmr
    V, F = weld(V, F)                                   # weld seams so QEM doesn't tear the panel
    if len(F) == 0:
        return V.astype(np.float32), F.astype(np.int64)
    target = max(4, int(len(F) * (1.0 - float(reduce))))
    s = pyfqmr.Simplify()
    s.setMesh(V.astype(np.float64), F.astype(np.int32))
    s.simplify_mesh(target_count=target, aggressiveness=7, preserve_border=True, verbose=False)
    Vo, Fo, _ = s.getMesh()
    return Vo.astype(np.float32), Fo.astype(np.int64)


def earclip_xz(P):
    """Triangulate a closed ~flat polygon (Nx3 world pts) by ear-clipping on its XZ projection."""
    n = len(P)
    if n < 3:
        return []
    pts = [(P[i][0], P[i][2]) for i in range(n)]
    V = list(range(n))
    area = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
    if area < 0:
        V.reverse()

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def in_tri(p, a, b, c):
        d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
        return not (((d1 < 0) or (d2 < 0) or (d3 < 0)) and ((d1 > 0) or (d2 > 0) or (d3 > 0)))
    tris, guard = [], 0
    while len(V) > 2 and guard < 20000:
        guard += 1
        ear = False
        m = len(V)
        for i in range(m):
            a, b, c = V[(i - 1) % m], V[i], V[(i + 1) % m]
            A, B, C = pts[a], pts[b], pts[c]
            if cross(A, B, C) <= 0:
                continue
            if any(in_tri(pts[V[j]], A, B, C) for j in range(m) if V[j] not in (a, b, c)):
                continue
            tris.append((a, b, c))
            del V[i]
            ear = True
            break
        if not ear:
            break
    return tris


_MAT_COLORS = None


def _mat_colors():
    global _MAT_COLORS
    if _MAT_COLORS is None:
        try:
            _MAT_COLORS = json.load(open(os.path.join(IO.DATA, "material_colors.json")))
        except Exception:
            _MAT_COLORS = {}
    return _MAT_COLORS


_SURF_KEYS = ("_SurfaceType", "_ZWrite")


def _mat_hidden(geo):
    """Material ids that are genuinely non-display (glass, particles); dropped at bake time.

    Classified from the Material assets, not from a checked-in list. HDRP puts BOTH truly
    transparent surfaces and *alpha-clipped opaque* ones above the plain Geometry queue, and
    the two are not interchangeable: an alpha-clipped material (`_SurfaceType` 0, `_ZWrite` 1,
    queue 2450-2549) is solid geometry with a cutout mask — metal grating, stair treads,
    railings, foliage cards. Dropping those deletes real surfaces. Only the transparent band
    (>=2750) is safe to drop, plus VFX/particle materials that take their queue from the shader
    and declare themselves transparent with depth writes off.

    Replaces data/material_hidden.json, which was carried in from an older repo and included
    138 alpha-clipped opaque materials — among them env_stairsMetal_mat, i.e. the Dreadnought's
    interior walkways.
    """
    hidden = set()
    for o in geo.objects:
        if o.type.name != "Material":
            continue
        try:
            m = o.read()
        except Exception:
            continue
        q = getattr(m, "m_CustomRenderQueue", None)
        if q is not None and q >= 2750:
            hidden.add(str(o.path_id))
            continue
        if q is not None and q >= 0:
            continue                        # explicit queue below the transparent band: keep
        f = {}
        try:
            for p in m.m_SavedProperties.m_Floats:
                n = p[0] if isinstance(p, (list, tuple)) else getattr(p, "first", None)
                v = p[1] if isinstance(p, (list, tuple)) else getattr(p, "second", None)
                if n in _SURF_KEYS:
                    f[n] = v
        except Exception:
            continue
        if f.get("_SurfaceType") == 1.0 and f.get("_ZWrite") == 0.0:
            hidden.add(str(o.path_id))      # queue comes from the shader; VFX/particles
    return hidden


def mat_color(mid):
    """The material's precomputed average base colour; falls back to a stable distinct HSV."""
    c = _mat_colors().get(str(mid))
    if c is not None:
        return np.array(c, np.float32)
    import colorsys
    x = (int(mid) & 0xFFFFFFFFFFFFFFFF) * 2654435761 & 0xFFFFFFFF
    h = (x % 360) / 360.0
    s = 0.45 + ((x >> 9) % 40) / 100.0
    v = 0.70 + ((x >> 17) % 25) / 100.0
    return np.array(colorsys.hsv_to_rgb(h, s, min(v, 0.95)), np.float32)


def smooth_normals(V, F):
    """Area-weighted vertex normals for an indexed mesh."""
    N = np.zeros_like(V)
    tri = V[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    ln[ln == 0] = 1
    return (N / ln).astype(np.float32)


class Glb:
    """Minimal indexed glTF 2.0 binary writer with KHR_mesh_quantization (int16 pos / int8 normals
    / uint8 colours; per-mesh dequant folded into the node translation+scale)."""

    def __init__(self):
        self.bin = bytearray()
        self.bufferViews, self.accessors, self.meshes = [], [], []
        self.materials, self.nodes = [], []

    def _view(self, data, target=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        off = len(self.bin)
        self.bin += data
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            bv["target"] = target
        self.bufferViews.append(bv)
        return len(self.bufferViews) - 1

    def _acc(self, arr, comp_type, type_, normalized=False, mn=None, mx=None, target=None):
        bv = self._view(arr.tobytes(), target)
        a = {"bufferView": bv, "componentType": comp_type, "count": int(arr.shape[0]), "type": type_}
        if normalized:
            a["normalized"] = True
        if mn is not None:
            a["min"] = mn
            a["max"] = mx
        self.accessors.append(a)
        return len(self.accessors) - 1

    def material(self, rgb, emissive=0.0):
        m = {"pbrMetallicRoughness": {"baseColorFactor": [float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0],
                                      "metallicFactor": 0.0, "roughnessFactor": 0.85},
             "doubleSided": True}
        if emissive:
            m["emissiveFactor"] = [float(rgb[0] * emissive), float(rgb[1] * emissive), float(rgb[2] * emissive)]
        self.materials.append(m)
        return len(self.materials) - 1

    def mesh(self, V, F, material, color=None):
        V = V.astype(np.float64)
        F = F.astype(np.int64)
        N = smooth_normals(V.astype(np.float32), F)
        mn, mx = V.min(0), V.max(0)
        center = (mn + mx) / 2.0
        half = np.maximum((mx - mn) / 2.0, 1e-4)
        q = np.round((V - center) / half * 32767.0).astype(np.int16)
        ni8 = np.round(np.clip(N, -1, 1) * 127.0).astype(np.int8)
        attrs = {"POSITION": self._acc(q, 5122, "VEC3", True,
                                       q.min(0).tolist(), q.max(0).tolist(), 34962),
                 "NORMAL": self._acc(ni8, 5120, "VEC3", True, target=34962)}
        if color is not None:
            cu8 = np.round(np.clip(color, 0, 1) * 255.0).astype(np.uint8)
            attrs["COLOR_0"] = self._acc(cu8, 5121, "VEC3", True, target=34962)
        if F.max() < 65536:
            idx = self._acc(F.reshape(-1).astype(np.uint16), 5123, "SCALAR", target=34963)
        else:
            idx = self._acc(F.reshape(-1).astype(np.uint32), 5125, "SCALAR", target=34963)
        self.meshes.append({"primitives": [{"attributes": attrs, "indices": idx,
                                             "material": material, "mode": 4}]})
        return len(self.meshes) - 1, center, half

    def instanced_node(self, mesh, T, R, S, extras=None):
        """One node drawing `mesh` once per (translation, rotation, scale) triple.

        The game draws e.g. 383 park fences as one mesh with 383 transforms; expanding those
        into vertex data cost 7.4x the geometry and was what decimation was fighting.
        EXT_mesh_gpu_instancing restores that: three.js GLTFLoader reads it natively and builds
        an InstancedMesh, which still raycasts (returning instanceId), so occlusion picking
        against this geometry stays possible.
        """
        T = np.asarray(T, np.float32)
        R = np.asarray(R, np.float32)
        S = np.asarray(S, np.float32)
        attrs = {"TRANSLATION": self._acc(T, 5126, "VEC3"),
                 "ROTATION": self._acc(R, 5126, "VEC4"),
                 "SCALE": self._acc(S, 5126, "VEC3")}
        n = {"mesh": mesh, "extensions": {"EXT_mesh_gpu_instancing": {"attributes": attrs}}}
        if extras:
            n["extras"] = extras
        self.nodes.append(n)
        return len(self.nodes) - 1

    def node(self, mesh, extras=None, translation=None, scale=None):
        n = {"mesh": mesh}
        if translation is not None:
            n["translation"] = [float(x) for x in translation]
        if scale is not None:
            n["scale"] = [float(x) for x in scale] if np.ndim(scale) else [float(scale)] * 3
        if extras:
            n["extras"] = extras
        self.nodes.append(n)
        return len(self.nodes) - 1

    def to_bytes(self, asset_extras=None):
        gltf = {"asset": {"version": "2.0", "generator": "sand3d glb"},
                # EXT_mesh_gpu_instancing is Used but NOT Required: a loader without it still
                # opens the file (those nodes just draw a single instance) rather than failing.
                "extensionsUsed": ["KHR_mesh_quantization", "EXT_mesh_gpu_instancing"],
                "extensionsRequired": ["KHR_mesh_quantization"],
                "buffers": [{"byteLength": len(self.bin)}],
                "bufferViews": self.bufferViews, "accessors": self.accessors,
                "materials": self.materials, "meshes": self.meshes, "nodes": self.nodes,
                "scenes": [{"nodes": list(range(len(self.nodes)))}], "scene": 0}
        if asset_extras:
            gltf["asset"]["extras"] = asset_extras
        js = json.dumps(gltf, separators=(",", ":")).encode()
        js += b" " * ((4 - len(js) % 4) % 4)
        bn = bytes(self.bin) + b"\x00" * ((4 - len(self.bin) % 4) % 4)
        total = 12 + 8 + len(js) + 8 + len(bn)
        out = bytearray()
        out += struct.pack("<III", 0x46546C67, 2, total)
        out += struct.pack("<II", len(js), 0x4E4F534A)
        out += js
        out += struct.pack("<II", len(bn), 0x004E4942)
        out += bn
        return bytes(out)


def tally_things(items):
    """items: iterable of (label, catkey, blueprint) -> [[label, cat, bp, count], ...] desc."""
    tc = {}
    for label, cat, bp in items:
        e = tc.get(bp)
        if not e:
            e = tc[bp] = [label, cat, bp, 0]
        e[3] += 1
    return sorted(tc.values(), key=lambda x: -x[3])


def _maxedge_cull(V, F, maxedge):
    if maxedge > 0:
        edge = np.maximum.reduce([np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1),
                                  np.linalg.norm(V[F[:, 2]] - V[F[:, 1]], axis=1),
                                  np.linalg.norm(V[F[:, 0]] - V[F[:, 2]], axis=1)])
        F = F[edge <= maxedge]
    return V, F


def bake_all(ctx, targets, inst_dir, sand_dir, proc_dir, out_dir,
             reduce=0.8, maxedge=0.0, keep_hidden=False):
    """Bake every target that has an instances file. Writes <out_dir>/<key>.glb.gz + manifest.json.
    Returns the manifest list."""
    os.makedirs(out_dir, exist_ok=True)
    names = json.load(open(os.path.join(IO.DATA, "island_names.json")))["islands"]

    print("  loading geometry bundles…", flush=True)
    geo = ctx.load(*GEO_BUNDLES)
    idx = {}
    for p, o in geo.container.items():
        if o.type.name == "GameObject" and p.endswith(".prefab"):
            idx.setdefault(p.split("/")[-1][:-7], o)
    print(f"  prefab index: {len(idx)}", flush=True)

    hidden_ids = set() if keep_hidden else _mat_hidden(geo)
    print(f"  non-display materials: {len(hidden_ids)}", flush=True)

    print("  loading EPB bundles for view map…", flush=True)
    env_epb = ctx.load(*EPB_BUNDLES)
    view_of = build_view_map(env_epb, ctx)
    print(f"  view map: {len(view_of)} blueprints "
          f"({sum(1 for v in view_of.values() if v)} with a view)", flush=True)

    view_cache, missing = {}, set()
    empty_views = {}

    def resolve_view(v):
        """Find v's prefab in the index, tolerating the two naming shapes the roster uses.

        The index is keyed by prefab BASENAME (see above), but view names arrive in three
        forms: a bare basename, a path-qualified one ("Weapons/item_antiReactorGun"), and
        one whose asset carries a "_prefab" suffix the blueprint name omits
        ("item_artefact_crystal" -> "item_artefact_crystal_prefab"). Matching only the raw
        string silently dropped every view of the latter two shapes.
        """
        base = v.split("/")[-1]
        return idx.get(v) or idx.get(base) or idx.get(base + "_prefab")

    def get_view(v):
        if v in view_cache:
            return view_cache[v]
        go = resolve_view(v)
        if go is None:
            missing.add(v)
            view_cache[v] = []
            return []
        parts = []
        fails = []
        for local, mo, mat_ids in prefab_meshes(go, fails, want_mats=True):
            try:
                V, groups = parse_obj_submeshes(mo.export())
            except Exception as e:
                V = None
                fails.append(("export-error", f"{getattr(mo,'m_Name','?')}: {type(e).__name__}: {e}"))
            if V is None or not groups:
                continue
            mkey0 = mo.object_reader.path_id
            for si, faces, vsub in groups:
                mid = mat_ids[si] if (mat_ids and si < len(mat_ids)) else (mat_ids[-1] if mat_ids else 0)
                if reduce and len(faces) > 1000:
                    vsub, faces = qem_decimate(vsub, faces, reduce)
                # Identify the submesh by its Mesh ASSET, not by the view that referenced it:
                # the same mesh is reused across many views, and keying on the view would store
                # a separate copy of the geometry for each one.
                parts.append((local, vsub, faces, mid, (mkey0, si, mid)))
        view_cache[v] = parts
        if not parts:
            empty_views[v] = (fails[0][1] if fails else "no MeshFilter / all LOD-filtered")
        return parts

    def repr_view(tid, depth=0):
        v = view_of.get(tid)
        if v:
            return v
        if depth > 6:
            return None
        e = IO.IDX.get(tid)
        if not e:
            return None
        for s in (e.get("spawns") or []):
            rv = repr_view(s, depth + 1)
            if rv:
                return rv
        return None

    cat_rgb = {}
    for k, _lbl, hexc in IO.CATS:
        h = hexc.lstrip("#")
        cat_rgb[k] = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0

    def merge_parts(parts, M):
        Vs, Fs, off = [], [], 0
        for local, verts, faces, _mid, _mk in parts:
            full = M @ local
            wv = (full @ np.c_[verts, np.ones(len(verts))].T).T[:, :3]
            Vs.append(wv)
            Fs.append(faces + off)
            off += len(wv)
        if not Vs:
            return None, None
        V = np.concatenate(Vs).astype(np.float32)
        F = np.concatenate(Fs)
        return _maxedge_cull(V, F, maxedge)

    manifest = []
    for name in targets:
        job = os.path.join(inst_dir, name + ".json")
        if not os.path.exists(job):
            continue
        key = name
        instances = json.load(open(job))["instances"]
        base_mat = {}
        base_tris = (0, 0)
        objs = []
        drop_base = {}
        drop_obj = {}
        for i in instances:
            if i.get("active") is False:
                continue
            bp = i["blueprintName"]
            M = np.array(i["matrix"], np.float64)
            # Revealing sand used to be skipped outright. It is exactly what a player wants to
            # see: it buries loot, and the same volumes are placed on an island AND its (Final)
            # twin (Archipel 6/6, Rauchwolke 7/7, MeereSauge 4/4, Venedig 3/3) even though only
            # the finale uncovers them -- so its position on the normal island is a map of what
            # the finale hides. It now classifies as its own "sand" category, which gives it a
            # legend row and a toggle, so it can be shown or hidden like anything else.
            r = IO.resolve(bp)
            if not r or r[1] is None:                       # ---- base (props / structure) ----
                vn = i["viewName"]
                parts = get_view(vn) if vn else None
                if not parts:
                    k = vn or f"(no view: {bp})"
                    drop_base[k] = drop_base.get(k, 0) + 1
                    continue
                # Group by the UNIQUE mesh (view + part index), not by material: each distinct
                # mesh is written once and every placement becomes a transform, instead of the
                # geometry being duplicated per instance.
                for local, verts, faces, mid, mkey in parts:
                    b = base_mat.get(mkey)
                    if b is None:
                        b = base_mat[mkey] = {"V": verts, "F": faces, "mid": mid, "X": []}
                    b["X"].append(M @ local)
            else:                                           # ---- interactable object ----
                thing_id, catkey = r
                view = repr_view(thing_id)
                parts = get_view(view) if view else None
                V = F = None
                if parts:
                    V, F = merge_parts(parts, M)
                else:
                    drop_obj[thing_id] = drop_obj.get(thing_id, 0) + 1
                center = M[:3, 3]
                objs.append((IO.label_for(thing_id), catkey, thing_id, V, F, center))

        if not base_mat and not objs:
            print(f"  {key}: empty, skipped", flush=True)
            continue

        g = Glb()
        mats = {k: g.material(cat_rgb[k], emissive=0.18) for k in cat_rgb}
        # ---- base: each distinct mesh written ONCE, placements as GPU instances ----
        if base_mat:
            n0 = nF = 0
            hidden = hidden_ids
            hid = []                       # (mid, tris) skipped as non-display materials
            gmat = {}                      # mid -> glTF material index (shared across meshes)
            worst_shear = 0.0
            for mkey, b in sorted(base_mat.items(),
                                  key=lambda kv: -len(kv[1]["F"]) * len(kv[1]["X"])):
                mid = b["mid"]
                ninst = len(b["X"])
                if str(mid) in hidden:
                    hid.append((mid, len(b["F"])))
                    continue
                V, F = _maxedge_cull(np.asarray(b["V"], np.float32), b["F"], maxedge)
                if not len(F):
                    continue
                n0 += len(F) * ninst        # triangles as drawn (instances expanded)
                nF += len(F)                # triangles actually STORED (mesh written once)
                Vg = to_gltf(V.astype(np.float64))
                Fg = F[:, ::-1]
                if mid not in gmat:
                    gmat[mid] = g.material(mat_color(mid))
                    g.materials[gmat[mid]]["name"] = f"mat_{mid}"
                mi, c, h = g.mesh(Vg, Fg, gmat[mid])
                # Fold the mesh's dequantisation (x*h + c) into every instance transform: the
                # node transform is the instances' PARENT under EXT_mesh_gpu_instancing, so it
                # cannot carry the dequant the way a plain node's translation/scale does.
                T, R, S = [], [], []
                for X in b["X"]:
                    A = _C3 @ X[:3, :3] @ _C3          # Unity->glTF for a transform
                    t = _C3 @ X[:3, 3]
                    tt, q, s, resid = decompose_trs(A, t)
                    worst_shear = max(worst_shear, resid)
                    Rm = np.array([[1 - 2 * (q[1] ** 2 + q[2] ** 2), 2 * (q[0] * q[1] - q[2] * q[3]),
                                    2 * (q[0] * q[2] + q[1] * q[3])],
                                   [2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[0] ** 2 + q[2] ** 2),
                                    2 * (q[1] * q[2] - q[0] * q[3])],
                                   [2 * (q[0] * q[2] - q[1] * q[3]), 2 * (q[1] * q[2] + q[0] * q[3]),
                                    1 - 2 * (q[0] ** 2 + q[1] ** 2)]])
                    T.append(tt + Rm @ (s * c))
                    R.append(q)
                    S.append(s * h)
                g.instanced_node(mi, T, R, S, extras={"base": True, "mid": str(mid)})
            base_tris = (n0, nF)
            if worst_shear > 1e-3:
                print(f"    [INSTANCING] worst TRS residual {worst_shear:.2e} — some placement "
                      f"has shear that a TRS instance cannot represent exactly", flush=True)
            if hid:
                ht = sum(t for _, t in hid)
                print(f"    [HIDDEN MATERIALS] {len(hid)} base material groups skipped as "
                      f"non-display = {ht} stored tris "
                      f"({100.0*ht/max(ht+nF,1):.1f}% of stored base):", flush=True)
                for mid, t in sorted(hid, key=lambda kv: -kv[1])[:10]:
                    print(f"      {t:7d} tris  mat_{mid}", flush=True)
        # ---- sand ground surface ----
        sp = os.path.join(sand_dir, key + ".npz")
        if os.path.exists(sp):
            T = np.load(sp)["tris"].astype(np.float64)
            soup = T.reshape(-1, 3)
            uniq, inv = np.unique(soup, axis=0, return_inverse=True)
            Vs = uniq
            Fs = inv.reshape(-1, 3)
            sand_mat = g.material(np.array([0.86, 0.74, 0.54], np.float32))
            mi, c, h = g.mesh(to_gltf(Vs), Fs[:, ::-1], sand_mat)
            g.node(mi, extras={"sand": True}, translation=c, scale=h)
        # ---- proc structures (spline floors/walls/fences) ----
        pp = os.path.join(proc_dir, key + ".json")
        if os.path.exists(pp):
            pj = json.load(open(pp))
            flV, flF, foff = [], [], 0
            wlV, wlF, woff = [], [], 0
            fcV, fcF, coff = [], [], 0
            for s in pj.get("splines", []):
                is_fence = s["kind"] == "SplineFenceGenerator"
                wall_h = next((v for v in (s.get("mb_height"), s.get("piers_height"),
                                           s.get("style_height")) if v), None)
                ho = s.get("mb_heightOffset") or 0.0
                closed = s.get("closed") or []
                for pi, poly in enumerate(s["polylines"]):
                    P = np.array(poly, np.float64)
                    if len(P) < 3:
                        continue
                    if is_fence:
                        half = 0.25
                        rail = []
                        for i in range(len(P)):
                            t = (P[(i + 1) % len(P)] - P[i - 1])
                            d = np.array([t[0], 0.0, t[2]])
                            nn = np.linalg.norm(d)
                            nrm = np.array([1.0, 0, 0]) if nn < 1e-6 else np.array([-d[2], 0, d[0]]) / nn
                            rail.append(P[i] + nrm * half)
                            rail.append(P[i] - nrm * half)
                        v = np.array(rail)
                        f = []
                        for i in range(len(P) - 1):
                            a, b, c, e = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
                            f.append((a, c, b))
                            f.append((b, c, e))
                        fcV.append(v)
                        fcF.append(np.array(f, np.int64) + coff)
                        coff += len(v)
                    else:
                        top = P.copy()
                        top[:, 1] += ho
                        tris = earclip_xz(top)
                        if not tris:
                            continue
                        flV.append(top)
                        flF.append(np.array(tris, np.int64) + foff)
                        foff += len(top)
                        isclosed = closed[pi] if pi < len(closed) else True
                        if wall_h and wall_h > 0 and isclosed:
                            bot = top.copy()
                            bot[:, 1] -= wall_h
                            n = len(top)
                            qv = np.concatenate([top, bot])
                            f = []
                            for i in range(n):
                                j = (i + 1) % n
                                tl, tr, bl, br = i, j, n + i, n + j
                                f += [(tl, bl, tr), (tr, bl, br)]
                            wlV.append(qv)
                            wlF.append(np.array(f, np.int64) + woff)
                            woff += len(qv)
            if flV:
                V = np.concatenate(flV)
                F = np.concatenate(flF)
                m = g.material(np.array([0.588, 0.514, 0.459], np.float32))
                g.materials[m]["name"] = "proc_floor"
                mi, c, h = g.mesh(to_gltf(V), F[:, ::-1], m)
                g.node(mi, extras={"base": True, "mid": "proc_floor"}, translation=c, scale=h)
            if wlV:
                V = np.concatenate(wlV)
                F = np.concatenate(wlF)
                m = g.material(np.array([0.744, 0.709, 0.668], np.float32))
                g.materials[m]["name"] = "proc_wall"
                mi, c, h = g.mesh(to_gltf(V), F, m)
                g.node(mi, extras={"base": True, "mid": "proc_wall"}, translation=c, scale=h)
            if fcV:
                V = np.concatenate(fcV)
                F = np.concatenate(fcF)
                m = g.material(np.array([0.5, 0.5, 0.5], np.float32))
                g.materials[m]["name"] = "proc_fence"
                mi, c, h = g.mesh(to_gltf(V), F[:, ::-1], m)
                g.node(mi, extras={"base": True, "mid": "proc_fence"}, translation=c, scale=h)
        # ---- shared marker meshes ----
        marker_mesh = {}

        def marker_for(catkey):
            if catkey not in marker_mesh:
                mi, _c, _h = g.mesh(to_gltf(_OCT_V.copy()), _OCT_F[:, ::-1], mats[catkey])
                marker_mesh[catkey] = mi
            return marker_mesh[catkey]

        # ---- objects ----
        for label, catkey, bp, V, F, center in objs:
            ex = {"t": label, "c": catkey, "b": bp}
            if V is not None and len(F):
                mi, c, h = g.mesh(to_gltf(V), F[:, ::-1], mats[catkey])
                g.node(mi, extras=ex, translation=c, scale=h)
            else:
                c = to_gltf(center.reshape(1, 3))[0]
                g.node(marker_for(catkey), extras=ex, translation=c, scale=0.6)

        extras = {"cats": [[k, l, c] for k, l, c in IO.CATS], "key": key}
        data = g.to_bytes(asset_extras=extras)
        with gzip.open(os.path.join(out_dir, key + ".glb.gz"), "wb", compresslevel=9) as gz:
            gz.write(data)
        nobj = len(objs)
        ngeo = sum(1 for o in objs if o[3] is not None)
        manifest.append({"key": key, "label": IO.loc_label(key, names),
                         "cat": IO.LOC_CAT.get(key, "island"), "glb": key + ".glb.gz",
                         "objects": nobj, "modelled": ngeo,
                         "things": tally_things((o[0], o[1], o[2]) for o in objs)})
        # base_tris = (drawn, stored): drawn counts every instance, stored counts each mesh
        # once. Their ratio is what GPU instancing buys over expanding placements to vertices.
        ratio = base_tris[0] / max(base_tris[1], 1)
        print(f"  {key}: {nobj} objects ({ngeo} modelled, {nobj - ngeo} markers), "
              f"base {base_tris[0]//1000}k drawn / {base_tris[1]//1000}k stored ({ratio:.1f}x "
              f"instanced), {len(g.nodes)} nodes -> {len(data)/1e6:.1f} MB raw", flush=True)
        # Anything that silently failed to produce geometry for THIS location.
        for lbl, d in (("base/structure", drop_base), ("interactable", drop_obj)):
            if d:
                n = sum(d.values())
                print(f"    [DROPPED {lbl}] {n} instances across {len(d)} distinct "
                      f"blueprints produced no mesh:", flush=True)
                for k2, c in sorted(d.items(), key=lambda kv: -kv[1])[:15]:
                    print(f"      {c:5d}x  {k2}", flush=True)
                if len(d) > 15:
                    print(f"      … and {len(d) - 15} more", flush=True)

    write_manifest(out_dir, manifest)
    if missing:
        print(f"\n[MISSING MODELS] {len(missing)} views NOT in prefab index:", flush=True)
        for v in sorted(missing):
            print(f"  {v}", flush=True)
    if empty_views:
        print(f"\n[EMPTY VIEWS] {len(empty_views)} views resolved but yielded no geometry:",
              flush=True)
        for v, why in sorted(empty_views.items()):
            print(f"  {v}: {why}", flush=True)
    return manifest


def write_manifest(out_dir, manifest):
    """Write/merge out_dir/manifest.json (merge keeps entries from prior/partial runs)."""
    mpath = os.path.join(out_dir, "manifest.json")
    prev = {}
    if os.path.exists(mpath):
        for e in json.load(open(mpath)).get("locations", []):
            prev[e["key"]] = e
    for e in manifest:
        prev[e["key"]] = e
    payload = {"cats": [[k, l, c] for k, l, c in IO.CATS], "loccats": IO.LOCCATS,
               "locations": sorted(prev.values(), key=lambda e: (e["cat"], e["label"]))}
    json.dump(payload, open(mpath, "w"), ensure_ascii=False, indent=1)
    print(f"  manifest: {len(prev)} locations -> {mpath}", flush=True)
