#!/usr/bin/env python3
"""Extract Spline*Generator data from each location prefab -> proc/<loc>.json.

Records the SplineContainer knot positions as world polylines (+ closed flag) and the serialized
mesh-builder height fields (piers/curbs/fences). HouseGenerator tiles are recorded but NOT rendered
by the bake (they are a subset of the env_buildingsCity* instances, which come from stage A).
What is realized at runtime is not established here — we only record the serialized prefab data.
Ported from proc_extract.py; batched to load the bundles once for all targets.
"""
import os
import json
import numpy as np

from . import odin
from .config import quat_to_mat

FLOOR_H = 3.5                                            # HouseGenerator._floorHeight const (dump.cs)
SPLINE_W = {"SplinePiersGenerator": 4.0, "SplineCurbGenerator": 2.5, "SplineFenceGenerator": 0.5}


def _trs_of(T):
    p, q, s = T.m_LocalPosition, T.m_LocalRotation, T.m_LocalScale
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(q.x, q.y, q.z, q.w) @ np.diag([s.x, s.y, s.z])
    M[:3, 3] = [p.x, p.y, p.z]
    return M


def extract_all(ctx, targets, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    env = ctx.load("islands_assets_all.bundle", "pois_assets_all.bundle", "sand_monoscripts.bundle",
                   "env_epb_assets_all.bundle", "epb_assets_all.bundle")
    prefabs = {p.split("/")[-1].replace(".prefab", ""): o for p, o in env.container.items()
               if o.type.name == "GameObject" and p.endswith(".prefab")}
    PID = {}                                            # path_id -> name (resolve house tile refs)
    for o in env.objects:
        if o.type.name == "GameObject":
            try:
                PID[o.path_id] = o.read().m_Name
            except Exception:
                pass

    def read_tt(co):
        try:
            return co.object_reader.read_typetree(ctx.nodes(co.m_Script.read(), safe=True))
        except Exception:
            return None

    def house_tiles(co):
        tt = read_tt(co)
        if tt is None:
            return None
        sd = tt.get("serializationData", {})
        refs = sd.get("ReferencedUnityObjects", [])
        sb = sd.get("SerializedBytes")
        if not sb:
            return None
        try:
            parsed = odin.parse(bytes(sb))
        except Exception:
            return None
        idmap = {}

        def collect(x):
            if isinstance(x, dict):
                if "$id" in x:
                    idmap[x["$id"]] = x
                for v in x.values():
                    collect(v)
            elif isinstance(x, list):
                for v in x:
                    collect(v)
        collect(parsed)

        def deref(x):
            if isinstance(x, odin.Ref) and x.kind == "internal":
                return idmap.get(x.val, x)
            return x
        rm = deref((parsed.get("roots", {}) or {}).get("resultModel"))
        if not isinstance(rm, dict):
            return None
        tf = rm.get("tiles")
        items = tf.get("$items") if isinstance(tf, dict) else tf
        if not items:
            return None
        flat = items[0] if (len(items) == 1 and isinstance(items[0], list)) else items
        out = []
        for t in flat:
            t = deref(t)
            if not isinstance(t, dict):
                continue
            eb = t.get("entityBlueprint")
            if not (isinstance(eb, odin.Ref) and eb.kind == "ext_index"):
                continue
            idx = eb.val
            if not isinstance(idx, int) or not (0 <= idx < len(refs)):
                continue
            pid = refs[idx].get("m_PathID")
            nm = PID.get(pid)
            if not nm:
                continue
            out.append({"bp": nm[:-4] if nm.endswith("_epb") else nm, "type": t.get("type")})
        return out or None

    for name in targets:
        if name not in prefabs:
            continue
        splines = []
        houses = []

        def walk(go, parent, seen, pactive=True):
            T = None
            comps = {}
            for c in go.m_Components:
                try:
                    co = c.read()
                    r = co.object_reader
                except Exception:
                    continue
                if r.type.name == "Transform":
                    T = co
                elif r.type.name == "MonoBehaviour":
                    try:
                        cls = co.m_Script.read().m_ClassName
                    except Exception:
                        continue
                    comps[cls] = co
            world = parent if T is None else parent @ _trs_of(T)
            active = pactive and (getattr(go, "m_IsActive", True) is not False)

            gkind = next((k for k in SPLINE_W if k in comps), None)
            if active and gkind and "SplineContainer" in comps:
                tt = read_tt(comps["SplineContainer"])
                if tt:
                    polys, closed = [], []
                    for sp in (tt.get("m_Splines") or []):
                        pts = []
                        for kn in sp.get("m_Knots", []):
                            pos = kn["Position"]
                            wv = (world @ np.array([pos["x"], pos["y"], pos["z"], 1.0]))[:3]
                            pts.append([float(wv[0]), float(wv[1]), float(wv[2])])
                        if len(pts) >= 2:
                            polys.append(pts)
                            closed.append(bool(sp.get("m_Closed", 0)))
                    if polys:
                        gtt = read_tt(comps[gkind]) or {}

                        def _f(x):
                            try:
                                return float(x)
                            except Exception:
                                return None
                        mb = gtt.get("meshBuilder") if isinstance(gtt.get("meshBuilder"), dict) else {}
                        st = gtt.get("style") if isinstance(gtt.get("style"), dict) else {}
                        splines.append({"kind": gkind, "width": SPLINE_W[gkind],
                                        "polylines": polys, "closed": closed,
                                        "piers_height": _f(gtt.get("height")),
                                        "mb_height": _f(mb.get("height")),
                                        "mb_heightOffset": _f(mb.get("heightOffset")),
                                        "style_height": _f(st.get("height"))})

            if active and "HouseGenerator" in comps:
                tiles = house_tiles(comps["HouseGenerator"])
                if tiles:
                    houses.append({"matrix": world.tolist(), "tiles": tiles})

            if T is not None:
                for ch in T.m_Children:
                    try:
                        tr = ch.read()
                        cg = tr.m_GameObject.read()
                    except Exception:
                        continue
                    pid = cg.object_reader.path_id
                    if pid in seen:
                        continue
                    seen.add(pid)
                    walk(cg, world, seen, active)

        walk(prefabs[name].read(), np.eye(4), set())
        path = os.path.join(out_dir, name + ".json")
        json.dump({"location": name, "splines": splines, "houses": houses, "floor_h": FLOOR_H},
                  open(path, "w"))
        nseg = sum(len(s["polylines"]) for s in splines)
        print(f"  {name}: {len(splines)} spline-gens ({nseg} polylines), {len(houses)} houses",
              flush=True)
