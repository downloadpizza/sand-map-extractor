#!/usr/bin/env python3
"""Emit the nested blueprint -> spawn-options side table the viewer's click panel loads (spawns.json).

A set/random spawner can turn into several items. Joins epb_component_index (via objects.resolve)
and spawn_detail into one small side file — no GLB re-bake needed. Pure JSON join (no game bundles).
Ported from make_spawn_table.py.

Neither loot NOR spawn WEIGHTS are baked here anymore — both are loot-relevant and the wiki owns
them. This file carries member STRUCTURE only (blueprint, label, category); the map reads each
member's roll % from the wiki's spawn-weights.json, keyed by the same spawner id + blueprint.

Loot is NOT baked here anymore. It used to bake a flat UNION of every loot-table row a container could
drop, which reads as "this is what's inside" — but the game rolls ONE weighted set and grants that set
(LootSetupDataComponent.RollEntry), so the union misrepresents the contents (the pile baked 52 rows yet
yields 5-6). The wiki now owns loot: it serves the real per-set structure from map-loot.json, keyed by
the same blueprint id (o.userData.b) carried below. Keep that id and the spawner members — they are the
whole join surface between this extractor and the wiki.
"""
import os
import json

from . import objects as IO

DETAIL = json.load(open(os.path.join(IO.DATA, "spawn_detail.json")))


def _member(bp, count=None):
    # Structure + display only: label, category, blueprint (and a count when >1). The
    # roll WEIGHT/pct is deliberately NOT emitted -- it is loot-relevant data, and the wiki
    # owns it now (spawn-weights.json, keyed by this same spawner id + member blueprint).
    r = IO.resolve(bp)
    label, cat = (IO.label_for(r[0]), r[1]) if r else (IO.humanize(bp), None)
    out = {"label": label, "cat": cat, "bp": (r[0] if r else bp)}
    if count not in (None, 1):
        out["count"] = count
    return out


def _members_of(bp):
    d = DETAIL.get(bp, {})
    if "set" in d:
        opts = []
        for s in d["set"]:
            for it in s.get("items", []):
                mbp = it.get("blueprint")
                if mbp:
                    opts.append(_member(mbp, it.get("count")))
        return opts
    e = IO.IDX.get(bp)
    if e and e.get("spawns"):
        seen, opts = set(), []
        for mbp in e["spawns"]:
            r = IO.resolve(mbp)
            key = r[0] if r else mbp
            if key not in seen:
                seen.add(key)
                opts.append(_member(mbp))
        return opts
    return []


def build(out_path):
    keyed = {r[0] for b in IO.IDX for r in [IO.resolve(b)] if r}
    bps = set(DETAIL) | {b for b, e in IO.IDX.items() if e.get("spawns")} | keyed
    table = {}
    for bp in bps:
        ent = {}
        m = _members_of(bp)
        if m:
            ent["m"] = m
        if ent:
            table[bp] = ent
    with open(out_path, "w") as f:
        json.dump(table, f, ensure_ascii=False, separators=(",", ":"))
    print(f"  spawns: {len(table)} blueprints -> {out_path}", flush=True)
    return table
