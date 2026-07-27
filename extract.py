#!/usr/bin/env python3
"""sand-map-extractor — extract every SAND location (islands / forts / POIs / events) from the game
files and bake browser-ready 3D assets.

One command, five stages, all driven off a location list REGENERATED from the game's own roster
configs (never a hard-coded catalog):

    roster    -> discover all islands/forts/POIs/events from islandrosters_assets_all.bundle
    instances -> stage A: placed EntityBlueprint instances per location   (work/instances/*.json)
    sand      -> faithful height-stamp + biome terrain surface            (work/sand/*.npz)
    proc      -> spline floors/walls/fences                               (work/proc/*.json)
    glb       -> stage B: one .glb.gz per location + manifest.json        (assets/*.glb.gz)
    spawns    -> spawner->loot side table for the click panel             (assets/spawns.json)

Point it at the game install (which provides GameAssembly.dll + global-metadata.dat + the asset
bundles) and it writes a self-contained assets/ folder for a consuming web app to serve. See
README.md.

    python extract.py --game /path/to/Sand
    python extract.py --game /path/to/Sand --only poi_SmallShip1,island_Factorio
    python extract.py --list                      # just print the discovered location list
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline.config import Ctx                                             # noqa: E402
from pipeline import roster, instances, heightmap, proc, glb, spawns        # noqa: E402
from pipeline import objects as IO                                          # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
ALL_STAGES = ["roster", "instances", "sand", "proc", "glb", "spawns"]
# categories to bake, in dropdown order (matches objects.LOCCATS; 'contract' locations are skipped)
TARGET_CATS = ["island", "fort", "poi", "event"]


def default_bundles(game_dir):
    return os.path.join(game_dir, "Sand_Data", "StreamingAssets", "aa", "StandaloneWindows64")


def discover_targets(roster_cats):
    """Ordered, de-duplicated location names across the baked categories (skip unresolved <fid:pid>)."""
    seen, out = set(), []
    for cat in TARGET_CATS:
        for e in roster_cats.get(cat, []):
            n = e["name"]
            if n.startswith("<") or n in seen:
                continue
            seen.add(n)
            out.append(n)
    return out


def main():
    ap = argparse.ArgumentParser(description="Extract + bake SAND locations as browser-ready 3D assets.")
    ap.add_argument("--game", default=os.environ.get("SAND_GAME"),
                    help="game install dir (has GameAssembly.dll + Sand_Data/). Or set $SAND_GAME.")
    ap.add_argument("--bundles", default=os.environ.get("SAND_BUNDLES"),
                    help="asset-bundle dir. Default: <game>/Sand_Data/StreamingAssets/aa/StandaloneWindows64.")
    ap.add_argument("--out", default=os.path.join(BASE, "assets"),
                    help="asset output dir (gets *.glb.gz, manifest.json, spawns.json). "
                         "Default: ./assets — point it straight at your web app's static dir "
                         "to skip the copy step.")
    ap.add_argument("--work", default=os.path.join(BASE, "work"),
                    help="intermediate cache dir (instances/sand/proc). Default: ./work")
    ap.add_argument("--only", help="comma-separated location names to limit to (subset of the roster)")
    ap.add_argument("--stages", default=",".join(ALL_STAGES),
                    help=f"comma-separated subset of {ALL_STAGES} to run (default: all)")
    ap.add_argument("--reduce", type=float, default=0.0,
                    help="QEM reduction 0..1 applied to every submesh over 1000 faces (fraction of "
                         "triangles removed). Defaults to 0 (off): placements are GPU-instanced, so "
                         "the mesh is stored once regardless of how often it appears and decimating "
                         "it buys little while costing detail. Kept as an escape hatch.")
    ap.add_argument("--dune-seed", type=int, default=1337, help="phase seed for the ISLAND-biome dune field")
    ap.add_argument("--dune-amp", type=float, default=1.0, help="scale on the data-derived dune amplitude")
    ap.add_argument("--no-dune", action="store_true", help="sand = poiHeight relief only (flat sea-level pad)")
    ap.add_argument("--keep-hidden-materials", action="store_true",
                    help="do NOT drop materials classified as non-display (glass, particles) "
                         "(diagnostic: shows what that classification is actually removing)")
    ap.add_argument("--list", action="store_true", help="print the discovered locations and exit")
    args = ap.parse_args()

    if not args.game:
        raise SystemExit("--game (or $SAND_GAME) is required. See README.md.")
    bundles = args.bundles or default_bundles(args.game)
    ctx = Ctx(args.game, bundles)
    ctx.check()
    os.makedirs(args.out, exist_ok=True)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    inst_dir = os.path.join(args.work, "instances")
    sand_dir = os.path.join(args.work, "sand")
    proc_dir = os.path.join(args.work, "proc")
    os.makedirs(args.work, exist_ok=True)
    roster_path = os.path.join(args.work, "roster.json")

    # ---- roster: always needed (target list + per-location category). Cached in work/roster.json. ----
    if "roster" in stages or not os.path.exists(roster_path):
        print("[roster] discovering locations from the game roster configs…", flush=True)
        roster_cats = roster.extract(ctx)
        json.dump({"categories": roster_cats}, open(roster_path, "w"), indent=1, ensure_ascii=False)
    else:
        roster_cats = json.load(open(roster_path))["categories"]
    IO.set_roster(roster_cats)

    targets = discover_targets(roster_cats)
    if args.only:
        want = set(s.strip() for s in args.only.split(","))
        targets = [t for t in targets if t in want]
    print(f"[roster] {len(targets)} locations: "
          + ", ".join(f"{c}={len(roster_cats.get(c, []))}" for c in TARGET_CATS), flush=True)

    if args.list:
        for cat in TARGET_CATS:
            names = [e["name"] for e in roster_cats.get(cat, []) if not e["name"].startswith("<")]
            print(f"\n{cat} ({len(names)}):")
            for n in names:
                print(f"  {n}")
        return
    if not targets:
        raise SystemExit("no locations to bake (check --only / roster).")

    if "instances" in stages:
        print("[instances] extracting placed objects…", flush=True)
        instances.extract_all(ctx, targets, inst_dir)

    if "sand" in stages:
        print("[sand] baking terrain surfaces…", flush=True)
        heightmap.bake_all(ctx, targets, inst_dir, sand_dir,
                           dune_seed=args.dune_seed, dune_amp=args.dune_amp, no_dune=args.no_dune)

    if "proc" in stages:
        print("[proc] extracting spline structures…", flush=True)
        proc.extract_all(ctx, targets, proc_dir)

    if "glb" in stages:
        print("[glb] baking glTF…", flush=True)
        glb.bake_all(ctx, targets, inst_dir, sand_dir, proc_dir, args.out, reduce=args.reduce,
                     keep_hidden=args.keep_hidden_materials)

    if "spawns" in stages:
        print("[spawns] building spawner/loot table…", flush=True)
        spawns.build(os.path.join(args.out, "spawns.json"))

    print(f"\nDone. Assets in {args.out}. Copy the contents into the static dir your map viewer "
          f"serves them from (see README.md, \"Deploy the bake\").")


if __name__ == "__main__":
    main()
