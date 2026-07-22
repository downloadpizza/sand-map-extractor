#!/usr/bin/env python3
"""Stage A: extract placed-object instances from each location prefab.

Walks the Transform hierarchy composing each node's world matrix, and for every placed
EntityBlueprint instance emits {blueprintName, viewName, matrix, path, active}:
  - matrix    = the instance's 4x4 world transform (island-local frame)
  - viewName  = the EPB's ViewDataComponent.name (renderable prefab address), or null
  - active    = active-in-hierarchy (this GO and all ancestors enabled); disabled props are
                filtered at bake time so toggled-off layout variants don't render.
Ported from island_instances.py; batched to load the bundles once for all targets.
"""
import os
import json
import numpy as np

from .config import trs, build_view_map


def _location_prefabs(env):
    """basename -> GameObject for every *.prefab in the loaded bundles."""
    return {p.split("/")[-1].replace(".prefab", ""): o
            for p, o in env.container.items()
            if o.type.name == "GameObject" and p.endswith(".prefab")}


def extract_all(ctx, targets, out_dir):
    """Write <out_dir>/<name>.json for each target prefab name. Returns the list of names written."""
    os.makedirs(out_dir, exist_ok=True)
    env = ctx.load("islands_assets_all.bundle", "pois_assets_all.bundle", "epb_assets_all.bundle",
                   "env_epb_assets_all.bundle", "sand_monoscripts.bundle")
    view_of = build_view_map(env, ctx)
    print(f"  EPB view map: {len(view_of)} blueprints, "
          f"{sum(1 for v in view_of.values() if v)} with a view", flush=True)
    prefabs = _location_prefabs(env)

    written = []
    for name in targets:
        if name not in prefabs:
            print(f"  [skip] {name}: prefab not found in bundles", flush=True)
            continue
        out, seen = [], set()

        def walk(go, parent, ppath, pactive):
            active = pactive and (getattr(go, "m_IsActive", True) is not False)
            path = ppath + "/" + getattr(go, "m_Name", "?")
            T = None
            for c in go.m_Components:
                try:
                    co = c.read()
                    r = co.object_reader
                except Exception:
                    continue
                if r.type.name == "Transform":
                    T = co
                    break
            world = parent if T is None else parent @ trs(T)
            for c in go.m_Components:
                try:
                    co = c.read()
                    r = co.object_reader
                except Exception:
                    continue
                if r.type.name == "MonoBehaviour":
                    sc = co.m_Script.read()
                    if sc.m_ClassName == "EntityBlueprint":
                        tt = r.read_typetree(ctx.nodes(sc))
                        bp = tt.get("blueprintName")
                        vn = view_of[bp] if bp in view_of else bp
                        out.append({"blueprintName": bp, "viewName": vn,
                                    "matrix": world.tolist(), "path": path, "active": active})
            if T is not None:
                for ch in T.m_Children:
                    try:
                        tr = ch.read()
                        cgo = tr.m_GameObject.read()
                    except Exception:
                        continue
                    pid = cgo.object_reader.path_id
                    if pid in seen:
                        continue
                    seen.add(pid)
                    walk(cgo, world, path, active)

        walk(prefabs[name].read(), np.eye(4), "", True)
        have_view = sum(1 for i in out if i["viewName"])
        path = os.path.join(out_dir, name + ".json")
        json.dump({"island": name, "count": len(out), "with_view": have_view,
                   "instances": out}, open(path, "w"))
        written.append(name)
        print(f"  {name}: {len(out)} instances ({have_view} with a view)", flush=True)
    return written
