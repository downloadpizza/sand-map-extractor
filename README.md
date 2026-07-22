# SAND 3D location viewer — standalone extractor + web viewer

A self-contained tool that reads the game **SAND**'s installed files and produces a browser-based,
fly-around 3D viewer of every placeable location (islands, forts, POIs, events). Each location
becomes one compressed `.glb` — a flat-shaded terrain/structure **base mesh** plus every
interactable object as its real model, tinted by category, clickable for `{label, category,
blueprint}` and searchable. Spawn-only things with no mesh (enemy / mission points) show as small
per-category markers.

There are two halves, and they are independent:

1. **`extract.py`** — the extractor. Reads the game install and bakes the viewer's assets. Needs
   Python + the packages in `requirements.txt`, and a copy of the game.
2. **`viewer/`** — the web viewer (`index.html` + `serve.py`). Once the assets are baked into it,
   this folder is all you need to serve. It needs no Python packages (just a browser).

If someone only wants to *look* at an already-baked viewer, hand them the `viewer/` folder. If they
want to *regenerate* it, they need the whole thing plus the game.

---

## ⚠️ Important: the terrain (sand) is NOT perfectly accurate, and we don't fully know why

The **objects, structures, and props are faithful** — they are read directly from the game's prefabs
at their authored positions. The **sand/terrain surface is a best-effort reconstruction and is known
to be wrong in places**, and the root cause is **unresolved**.

What we know:

- The terrain is a line-for-line port of the game's decompiled height-stamp pipeline (see
  `pipeline/heightmap.py` and `pipeline/groundgen.py`). The per-stamp math has been verified
  bit-exact against the game binary.
- Despite that, the reconstructed surface does **not** line up with the object layer everywhere. On
  some islands the sand sits noticeably too low around the objects (e.g. the naval mines, which
  in-game rest exactly on the surface, float above our sand). The discrepancy is **spatially
  structured** (it varies across an island — it is *not* a constant offset you can add away) and
  differs from island to island.
- The likely-missing piece is the **seeded per-world biome height layer** (`worldHeight`): the game
  composes the island's stamp heightmap with a biome dune/elevation field that is generated per game
  session from a world seed we cannot recover offline. We port a faithful ISLAND-biome dune field,
  but the exact realization the game used is not knowable from the files alone.

Bottom line: **treat the sand as approximate.** The object positions are trustworthy; the ground
they sit on is our reconstruction and may be visibly off. Do not read precise elevations off the
terrain. This is a genuine open problem, not a tuning knob — please don't "fix" it by shifting or
scaling the whole surface (that has been tried; the error is a shape mismatch, not an offset).

You can toggle the terrain off in the viewer (the "Hide terrain" button) if you only care about the
objects.

---

## Requirements

- **Python 3.9+**
- The Python packages in `requirements.txt` (`UnityPy`, `TypeTreeGeneratorAPI`, `numpy`, `Pillow`,
  `pyfqmr`)
- A **local install of SAND** (the extractor reads files from it — nothing is downloaded, no network,
  no game process is launched). It needs, inside the game directory:
  - `GameAssembly.dll`
  - `Sand_Data/il2cpp_data/Metadata/global-metadata.dat`
  - `Sand_Data/StreamingAssets/aa/StandaloneWindows64/` — the asset bundles (~7 GB)
- A modern **Chromium browser** (Chrome / Edge) to view — the viewer inflates the gzipped GLBs with
  `DecompressionStream`, which Firefox/Safari historically lack. It also loads three.js from a CDN,
  so the *first* open wants internet.

> **Note on the Unity/game version.** This build targets SAND on Unity `6000.0.40f1`. If a game
> update changes the Unity version, edit `UNITY` at the top of `pipeline/config.py`. The extractor
> already discovers the content-hashed dedup bundle by glob, so ordinary repacks don't break it, but
> the small reference tables in `data/` are derived from a specific build and may drift after a large
> update (see "How it works" below).

## Install

```bash
cd sand3d
python -m venv venv
venv/bin/pip install -r requirements.txt        # Windows: venv\Scripts\pip install -r requirements.txt
```

## Run the extractor

Point it at your game install. On Linux/macOS:

```bash
venv/bin/python extract.py --game /path/to/SteamLibrary/steamapps/common/Sand
```

On Windows:

```bat
venv\Scripts\python extract.py --game "D:\SteamLibrary\steamapps\common\Sand"
```

You can also set the environment variable `SAND_GAME` instead of passing `--game`. The bundle
directory is derived from `--game` automatically; override it with `--bundles` (or `$SAND_BUNDLES`)
if your bundles live elsewhere.

This discovers every location, then runs five stages. The intermediate results are cached under
`work/`; the browser-ready output lands in `viewer/assets/` (kept separate from the viewer's own
`index.html` / `serve.py`, which live in the `viewer/` root):

```
roster    -> discover all islands/forts/POIs/events from the game's roster configs
instances -> placed objects per location            (work/instances/*.json)
sand      -> terrain surface (see caveat above)      (work/sand/*.npz)
proc      -> spline floors/walls/fences              (work/proc/*.json)
glb       -> one <location>.glb.gz + manifest.json   (viewer/assets/*.glb.gz)
spawns    -> spawner -> loot side table              (viewer/assets/spawns.json)
```

A full run over all ~60 locations reads the whole ~7 GB bundle set and takes a while (tens of
minutes) and a few GB of RAM. Intermediate results are cached under `work/`, so re-running is cheaper.

**The location list is not hard-coded** — it is regenerated from the game's own `LocationRosterConfig`
assets every run, so whatever islands/forts/POIs/events the current build ships are what you get.

### Useful options

```bash
python extract.py --list                                  # print the discovered locations, don't bake
python extract.py --game … --only island_Factorio,poi_SmallShip1   # just these
python extract.py --game … --stages glb                   # re-bake GLBs only (reuse cached work/)
python extract.py --game … --reduce 0.6                   # lighter terrain decimation (more detail, bigger files)
python extract.py --game … --no-dune                      # terrain = stamp relief only, no biome dune layer
```

- `--stages` takes any comma-separated subset of `roster,instances,sand,proc,glb,spawns`. Stages read
  their inputs from `work/`, so you can, e.g., tweak `--reduce` and re-run only `glb`.
- `--reduce` (0–1) is the base-terrain QEM decimation target (fraction of triangles removed; preserves
  walls/edges, drops flat-surface detail; objects always keep full detail).

## View it

The bake wrote the assets into `viewer/assets/`; serve the `viewer/` root:

```bash
cd viewer
python serve.py            # serves http://localhost:8000/ with caching disabled
```

Open **http://localhost:8000/** in Chrome/Edge. Controls: drag = orbit, scroll = zoom, right-drag =
pan, **WASD / QE = fly** (hold Shift for slow), hover = tooltip, click = inspect, sidebar = filter by
category / search, "Hide terrain" toggles the sand.

`serve.py` uses only the Python standard library — no venv needed just to view. Any static file
server works too (`python -m http.server`), but `serve.py` disables caching so re-bakes show up
immediately. `file://` does **not** work (browsers block `fetch()` of local files).

To hand the viewer to someone else, zip up the `viewer/` folder after a bake — it is fully
self-contained (aside from the three.js CDN fetch on first open).

---

## How it works (layout)

```
sand3d/
├── extract.py            # the one CLI entry point (orchestrates all stages)
├── requirements.txt
├── README.md
├── pipeline/             # the extraction library
│   ├── config.py         # game/bundle paths, IL2CPP TypeTree loader, bundle glob-discovery, shared helpers
│   ├── roster.py         # regenerate the location list from the game's roster configs
│   ├── instances.py      # stage A: placed EntityBlueprint instances
│   ├── heightmap.py      # sand surface — faithful height-stamp port (see caveat)
│   ├── groundgen.py      # biome dune-height port (used by heightmap)
│   ├── geometry.py       # prefab mesh resolution (LOD0 meshes -> world triangles)
│   ├── objects.py        # interactable classification (spawner -> payload -> category)
│   ├── proc.py           # spline floors/walls/fences
│   ├── glb.py            # stage B: glTF baker + manifest
│   ├── spawns.py         # spawner/loot side table
│   └── odin.py           # Sirenix Odin binary reader (for serialized blobs)
├── data/                 # small reference tables derived from the game build (shipped)
│   ├── epb_component_index.json   # every EntityBlueprint's components + itemType (classification)
│   ├── items_registry.json        # blueprint -> display name
│   ├── island_names.json          # prefab -> in-game toponym
│   ├── material_colors.json       # material id -> average base colour
│   ├── material_hidden.json       # transparent/non-display materials to drop
│   ├── biome_configs.json         # VoronoiDunes biome config (dune generator input)
│   ├── spawn_detail.json          # spawner set weights + loot table ids
│   └── loot_tables.json           # loot table id -> item drops
└── viewer/               # servable root (only these two files are tracked source)
    ├── index.html        # the three.js viewer (fetches everything from assets/)
    ├── serve.py          # no-cache static server
    └── assets/           # GENERATED by a bake: *.glb.gz + manifest.json + spawns.json (gitignored)
```

The extractor builds Unity typetrees live from `GameAssembly.dll` + `global-metadata.dat`, so it
reads the bundles without any prebaked schema. The files under `data/` are **derived reference
tables** extracted from a specific game build (used for object naming/classification, material
colours, and the biome config). They are small and reasonably stable across builds, but a large game
update could stale them (e.g. material colours are keyed by material id — if those change, unknown
materials fall back to deterministic distinct colours, so the viewer still works, just less
accurately). Regenerating them from scratch requires the fuller reverse-engineering toolkit this was
carved out of.

## Troubleshooting

- **"input check failed"** — the extractor couldn't find `GameAssembly.dll`, the metadata, or the
  bundles. Check `--game` points at the folder that contains `GameAssembly.dll` and `Sand_Data/`.
- **Viewer shows "Couldn't load manifest.json"** — you opened `index.html` over `file://`, or the
  bake hasn't run. Serve the folder (`python serve.py`) and make sure `viewer/manifest.json` exists.
- **Blank / no GLB inflate** — use Chrome or Edge; the viewer needs `DecompressionStream`.
- **Terrain looks wrong** — expected; see the caveat at the top. Toggle it off with "Hide terrain".
```
