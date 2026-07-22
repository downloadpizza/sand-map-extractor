#!/usr/bin/env python3
"""Prefab mesh resolution: walk a view prefab's Transform hierarchy, collect LOD0 MeshFilter
meshes (decoded via UnityPy's OBJ export), and return them with their prefab-local transforms.

Library functions only (the batch CLI of the original island_geometry.py is not part of the
standalone). parse_obj / parse_obj_submeshes UNDO UnityPy's built-in Unity(LH)->glTF(RH)
conversion so meshes come back in raw Unity space; the single Unity->glTF conversion is applied
once downstream in glb.to_gltf.
"""
import re
import numpy as np

# skip lower LODs (_LOD1..n) AND impostor billboards (…_Impostor) — flat camera-facing planes.
LOD_RE = re.compile(r"(_LOD[1-9]\d*|_Impostor)$", re.IGNORECASE)


def quat_to_mat(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def trs(t):
    p, q, s = t.m_LocalPosition, t.m_LocalRotation, t.m_LocalScale
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(q.x, q.y, q.z, q.w) @ np.diag([s.x, s.y, s.z])
    M[:3, 3] = [p.x, p.y, p.z]
    return M


def parse_obj(text):
    """Wavefront OBJ -> (Nx3 verts, Mx3 triangle indices) in RAW UNITY (left-handed) space.

    UnityPy's MeshExporter already converts Unity LH -> RH (negate vertex X, reverse winding);
    we UNDO both so the returned verts/faces are raw Unity-space, matching the placement matrix
    they get composed with. The single Unity->glTF conversion is applied once downstream.
    """
    vs, fs = [], []
    for line in text.splitlines():
        if line.startswith("v "):
            vs.append([float(x) for x in line[2:].split()])
        elif line.startswith("f "):
            idx = [int(p.split("/")[0]) for p in line[2:].split()]
            for k in range(1, len(idx) - 1):           # fan-triangulate
                fs.append((idx[0] - 1, idx[k] - 1, idx[k + 1] - 1))
    if not vs or not fs:
        return None, None
    V = np.array(vs, np.float32)
    V[:, 0] = -V[:, 0]                                  # undo UnityPy's X-negation -> raw Unity space
    F = np.array(fs, np.int64)[:, ::-1]                 # undo UnityPy's winding reversal
    return V, F


_GROUP_RE = re.compile(r"_(\d+)\s*$")


def parse_obj_submeshes(text):
    """Wavefront OBJ -> (verts Nx3, [(submesh_index, faces Mx3 remapped, used_vert_idx), ...]).

    Splits triangles per submesh (via the `g <name>_<i>` group lines) so each can be tagged with
    MeshRenderer.m_Materials[i]. Each submesh's faces are remapped to a compact local vertex set.
    """
    vs, groups, cur, faces = [], [], None, {}
    order = []
    for line in text.splitlines():
        if line.startswith("v "):
            vs.append([float(x) for x in line[2:].split()])
        elif line.startswith("g "):
            m = _GROUP_RE.search(line)
            cur = int(m.group(1)) if m else None       # submesh index, or None for the mesh-level group
            if cur is not None and cur not in faces:
                faces[cur] = []
                order.append(cur)
        elif line.startswith("f ") and cur is not None:
            idx = [int(p.split("/")[0]) for p in line[2:].split()]
            for k in range(1, len(idx) - 1):
                faces[cur].append((idx[0] - 1, idx[k] - 1, idx[k + 1] - 1))
    if not vs or not faces:
        return None, None
    V = np.array(vs, np.float32)
    V[:, 0] = -V[:, 0]                                  # undo UnityPy's X-negation -> raw Unity space
    out = []
    for si in order:
        F = np.array(faces[si], np.int64)[:, ::-1]      # undo UnityPy's winding reversal
        if not len(F):
            continue
        used = np.unique(F)
        remap = np.full(len(V), -1, np.int64)
        remap[used] = np.arange(len(used))
        out.append((si, remap[F], V[used]))
    return V, out


def prefab_meshes(go, fails=None, want_mats=False):
    """Walk a prefab; yield (prefab_local_matrix, Mesh obj) for each LOD0 MeshFilter.

    If want_mats=True, yield (matrix, Mesh, mat_pathids) where mat_pathids is the sibling
    MeshRenderer.m_Materials path-id list (mat_pathids[i] pairs with the mesh's submesh i).
    The ROOT is entered at identity (its authoring-scene TRS is meaningless at runtime).
    `fails` (optional list) collects (reason, detail) for MeshFilters whose mesh won't load.
    """
    out, seen = [], set()
    lod_skip = set()          # MeshRenderer path-ids that belong to LOD1+ of some LODGroup

    def walk(g, world):
        T = None
        mfilter = None
        mats = []
        mrend = None
        for c in g.m_Components:
            try:
                co = c.read()
                r = co.object_reader
            except Exception:
                continue
            if r.type.name == "Transform":
                T = co
            elif r.type.name == "MeshFilter":
                mfilter = co
            elif r.type.name == "MeshRenderer":
                mrend = r.path_id
                if want_mats:
                    mats = [getattr(mp, "m_PathID", 0)
                            for mp in (getattr(co, "m_Materials", None) or [])]
            elif r.type.name == "LODGroup":
                # Unity records LOD membership structurally, per renderer. That is the only
                # trustworthy source here: the _LOD<n> convention is on the GameObject, not on
                # the Mesh asset LOD_RE inspects, and it is not applied consistently. Every
                # level below LOD0 -- including the billboard/impostor level flagged by
                # m_LastLODIsBillboard -- is geometry the game never shows at full detail, and
                # is co-located with LOD0, so baking it stacks overlapping duplicates.
                for lvl, lod in enumerate(getattr(co, "m_LODs", None) or []):
                    if lvl == 0:
                        continue
                    for lr in (getattr(lod, "renderers", None) or []):
                        pid = getattr(getattr(lr, "renderer", None), "m_PathID", None)
                        if pid:
                            lod_skip.add(pid)
        # A LODGroup sits on an ancestor of the levels it governs, so lod_skip is always
        # populated before the LOD children are reached by this depth-first walk.
        if mfilter is not None and mrend not in lod_skip:
            m = getattr(mfilter, "m_Mesh", None)
            if m is None:
                if fails is not None:
                    fails.append(("no-mesh", getattr(g, "m_Name", "?")))
            else:
                try:
                    mo = m.read()
                except Exception as e:
                    if fails is not None:
                        fails.append(("read-error", f"{getattr(g,'m_Name','?')}: {type(e).__name__}: {e}"))
                    mo = None
                if mo is not None and not LOD_RE.search(getattr(mo, "m_Name", "")):
                    out.append((world, mo, mats) if want_mats else (world, mo))
        if T is not None:
            for ch in T.m_Children:
                try:
                    ctr = ch.read()
                    cg = ctr.m_GameObject.read()
                except Exception:
                    continue
                pid = cg.object_reader.path_id
                if pid in seen:
                    continue
                seen.add(pid)
                walk(cg, world @ trs(ctr))      # child world = this @ child-local

    walk(go.read(), np.eye(4))                  # root at identity (ignore root TRS)
    return out
