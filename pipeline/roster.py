#!/usr/bin/env python3
"""Extract the authoritative placeable-location catalog from the game's location rosters.

islandrosters_assets_all.bundle holds LocationRosterConfig assets. Each config's `locations` is a
list of PPtrs to an IslandConfigBehaviour / PoiConfigBehaviour / LocationConfigBehaviour component
on a location prefab; we hop component -> m_GameObject -> prefab container name. The `main*` rosters
are the live game pool. This is regenerated from the game every run — so the extraction target list
(all islands / forts / POIs / events) is never a hard-coded file.

Returns {category: [ {name, weight}, ... ]}  for island / fort / poi / event / contract.
Ported from reverse/extract_location_rosters.py.
"""
import re
from collections import Counter

CAT = {"mainIslands": "island", "mainForts": "fort", "mainPois": "poi",
       "mainEvents": "event", "mainContracts": "contract"}


def _afn(x):
    return getattr(getattr(x, "assets_file", None) or getattr(x, "assetsfile", None), "name", None)


def _cab(p):
    g = re.search(r"CAB-[0-9a-f]+", p or "")
    return g.group(0) if g else p


def extract(ctx):
    """-> {category: [{name, weight}, ...]}  (live main* pools, weight = times listed)."""
    env = ctx.load("islandrosters_assets_all.bundle", "islands_assets_all.bundle",
                   "pois_assets_all.bundle", "sand_monoscripts.bundle")
    cont, obj = {}, {}
    for p, o in env.container.items():
        if o.type.name == "GameObject":
            cont[(_afn(o), o.path_id)] = p.split("/")[-1].replace(".prefab", "")
    for o in env.objects:
        obj[(_afn(o), o.path_id)] = o

    def prefab_name(tcab, pid):
        mb = obj.get((tcab, pid))
        if not mb:
            return None
        try:
            return cont.get((tcab, mb.read().m_GameObject.path_id))
        except Exception:
            return None

    out = {}
    for o in env.objects:
        if o.type.name != "MonoBehaviour":
            continue
        d = o.read()
        sc = d.m_Script.read()
        if sc.m_ClassName != "LocationRosterConfig" or d.m_Name.replace("locationRoster_", "") not in CAT:
            continue
        cat = CAT[d.m_Name.replace("locationRoster_", "")]
        af = o.assets_file
        exts = af.externals
        tt = o.read_typetree(ctx.nodes(sc))
        names = []
        for e in tt["locations"]:
            fid, pid = e["m_FileID"], e["m_PathID"]
            tcab = af.name if fid == 0 else _cab(getattr(exts[fid - 1], "path", ""))
            names.append(prefab_name(tcab, pid) or f"<{fid}:{pid}>")
        c = Counter(names)
        out[cat] = [{"name": n, "weight": w} for n, w in c.most_common()]
    return out
