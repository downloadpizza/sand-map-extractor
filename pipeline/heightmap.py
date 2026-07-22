#!/usr/bin/env python3
"""FAITHFUL port of SAND's POI/island height-stamp pipeline — a line-for-line translation of the
decompiled GameAssembly.dll (Unity 6000.0.40f1, IL2CPP). Iterates HEIGHTMAP TEXELS exactly like the
game, so the signs are whatever the game's signs are.

Ported functions (RVA in GameAssembly.dll): PoiHeightMapGeneratorModule.Generate 0x4917CA0,
ResetHeightMapJob 0x491CBD0, ScaleHeightMapJob 0x491CC40, TerrainStampsUtils.CreateStampTransformData
0x491E9B0, PlaceHeightStampJob.Execute 0x4914F50, GetRotatedStampIndex 0x4909C10, RemapHeight
0x49092B0, BlendHeight 0x4909180, HeightmapMixerHelper.MixHeights 0x4910640.

DEFAULT OUTPUT = island-local terrain MAX(poiHeight, globalHeightOffset+dune). poiHeight is the stamp
intermediate; the dune layer is the faithful ISLAND-biome VoronoiDunes port (groundgen.py). See the
project docs for the honest caveats about the seeded biome realization. All numeric code below is
copied verbatim from reverse/island_heightmap.py.
"""
import os
import json
import numpy as np

from . import groundgen
from .config import trs
from .objects import DATA

STAMP_CLASS = "TerrainHeightStampBehaviour"

# --- binary constants (verified by reading GameAssembly.dll) ---------------------------------------
CHUNK_RESOLUTION = 128
CHUNK_METERS = 256.0
STEP = CHUNK_METERS / CHUNK_RESOLUTION      # = 2.0 m/texel
ORIGIN = 128.0
MAXISLAND = 800.0
U16 = 65535.0
DEG2RAD = 0.017453292
RESERVED_SEA = 195.0
GLOBAL_HEIGHT_OFFSET = 100.0
ADD, SUB, MUL, MAX, MIN = 0, 1, 2, 3, 4


def _round(x):
    return np.floor(np.asarray(x, np.float64) + 0.5).astype(np.int64)


def remap_height(h, rx, ry):
    """PlaceHeightStampJob.RemapHeight @0x49092B0: clamp input to [rx,ry] then (h-rx)/(ry-rx)."""
    h = np.where(h > ry, ry, h)
    h = np.where(h < rx, rx, h)
    return (h - rx) / (ry - rx)


def create_stamp_transform_data(pos, yaw_deg, scale, texW, texH, WW, WH, res, ox, oz):
    """TerrainStampsUtils.CreateStampTransformData @0x491E9B0."""
    sx, sz = float(scale[0]), float(scale[2])
    th = yaw_deg * DEG2RAD
    c, s = np.cos(th), np.sin(th)
    f4 = abs(sx * c) + abs(sz * s)       # AABB width
    f5 = abs(sx * s) + abs(sz * c)       # AABB height
    compression = min(f4 / sx, f5 / sz)
    center_x = int(_round((0.5 + (pos[0] - ox) / WW) * res))
    center_y = int(_round((0.5 + (oz - pos[2]) / WH) * res))
    halfW_x = int(_round((f4 / WW) * res * 0.5))
    halfW_y = int(_round((f5 / WH) * res * 0.5))
    return dict(comp=compression, cx=center_x, cy=center_y, hwx=halfW_x, hwy=halfW_y,
                cosT=float(c), sinT=float(s), resX=texW, resY=texH)


def get_rotated_stamp_index(x_pix, y_pix, std):
    """StampTransformData.GetRotatedStampIndex @0x4909C10 (vectorised)."""
    ix = (x_pix.astype(np.float64) * std["comp"]) / (2.0 * std["hwx"])
    iy = (y_pix.astype(np.float64) * std["comp"]) / (2.0 * std["hwy"])
    c, s = std["cosT"], std["sinT"]
    vx = c * ix + s * iy
    vz = -s * ix + c * iy
    tX = _round((vx + 0.5) * std["resX"])
    tY = _round((vz + 0.5) * std["resY"])
    ok = (tX >= 0) & (tX < std["resX"]) & (tY >= 0) & (tY < std["resY"])
    return np.where(ok, tY * std["resY"] + tX, -1), ok


def blend_into(height, region, widx, new_h, power, vo_norm, bm, region_val):
    """PlaceHeightStampJob.BlendHeight @0x4909180 (scatter into the global heightmap)."""
    old = height[widx]
    contr = new_h * power
    if bm == ADD:
        m = new_h != 0.0
        height[widx] = np.where(m, old + contr + vo_norm, old)
    elif bm == SUB:
        m = new_h != 0.0
        height[widx] = np.where(m, old - contr, old)
    elif bm == MUL:
        height[widx] = (contr + 1.0) * old
    elif bm == MAX:
        m = new_h != 0.0
        height[widx] = np.where(m, np.maximum(old, contr + vo_norm), old)
    elif bm == MIN:
        m = new_h != 0.0
        height[widx] = np.where(m, np.minimum(old, contr + vo_norm), old)


def place_stamp(stamp, height, res, WW, WH, ox, oz):
    """PlaceHeightStampJob.Execute @0x4914F50 over the stamp's local box, clipped to [0,res)."""
    tex, pos, yaw, scale, remap, bm = stamp
    H, W = tex.shape
    std = create_stamp_transform_data(pos, yaw, scale, W, H, WW, WH, res, ox, oz)
    hwx, hwy, cx, cy = std["hwx"], std["hwy"], std["cx"], std["cy"]
    if hwx <= 0 or hwy <= 0:
        return
    x0 = max(-hwx, -cx)
    x1 = min(hwx, res - cx)
    y0 = max(-hwy, -cy)
    y1 = min(hwy, res - cy)
    if x0 >= x1 or y0 >= y1:
        return
    xs = np.arange(x0, x1)
    ys = np.arange(y0, y1)
    XP, YP = np.meshgrid(xs, ys)
    texel, ok = get_rotated_stamp_index(XP, YP, std)
    gx = cx + XP
    gy = cy + YP
    widx = (gy * res + gx).ravel()
    ok = ok.ravel()
    texel = texel.ravel()
    sel = ok & (texel >= 0)
    if not sel.any():
        return
    widx = widx[sel]
    texel = texel[sel]
    g = tex.ravel()[texel] / U16
    r = remap_height(g, remap[0], remap[1])
    power = float(scale[1]) / MAXISLAND
    vo_norm = min(max(pos[1] / MAXISLAND, 0.0), 1.0)
    blend_into(height, None, widx, r.astype(np.float64), power, vo_norm, bm, None)


def generate(stamps, sizeInChunks, ox, oz):
    """PoiHeightMapGeneratorModule.Generate @0x4917CA0."""
    res = CHUNK_RESOLUTION * sizeInChunks + 3
    WW = WH = sizeInChunks * CHUNK_METERS
    height = np.zeros(res * res, np.float64)
    for st in stamps:
        place_stamp(st, height, res, WW, WH, ox, oz)
    height = np.clip(height, 0.0, 1.0) * MAXISLAND
    return height.reshape(res, res), res, WW, WH


def effective_reserved_height(use_sea_level, reserved_height_prefab):
    return RESERVED_SEA if use_sea_level else float(reserved_height_prefab or 0.0)


def island_local_terrain(poi, reserved, dune_dev):
    """Island-local ground for a useSeaLevel island: H = MAX(poiHeight, worldHeight) where
    worldHeight = globalHeightOffset(100) + dune. See reverse/island_heightmap.py for the derivation."""
    poi = np.asarray(poi, np.float64)
    return np.maximum(poi, np.asarray(dune_dev, np.float64))


def island_dune_dev(wx2d, wz2d, cfg, seed=1337, amp_scale=1.0):
    """Absolute biome floor worldHeight = globalHeightOffset(100) + dune (faithful VoronoiDunes port)."""
    dune = groundgen.sample_voronoi_dunes(wx2d, wz2d, cfg, seed_base=int(seed)) * amp_scale
    return GLOBAL_HEIGHT_OFFSET + dune


def texel_world_xz(res, WW, WH, ox, oz):
    gcol = np.arange(res)
    grow = np.arange(res)
    wx = ox + WW * (gcol / res - 0.5)
    wz = oz - WH * (grow / res - 0.5)
    return wx, wz


# ---- prefab loading -------------------------------------------------------------------------------
def _load_env(ctx):
    """Load the stamp/config bundles once; return (prefabs, tex_fn)."""
    env = ctx.load("islands_assets_all.bundle", "pois_assets_all.bundle",
                   "terrainstamps_assets_all.bundle", "sand_monoscripts.bundle")
    prefabs = {p.split("/")[-1].replace(".prefab", ""): o for p, o in env.container.items()
               if o.type.name == "GameObject" and p.endswith(".prefab")}
    texobj = {p.split("/")[-1]: o for p, o in env.container.items() if o.type.name == "Texture2D"}
    tcache = {}

    def tex(nm):
        k = nm + ".png"
        if k not in tcache:
            if k in texobj:
                t = texobj[k].read()
                tcache[k] = (np.frombuffer(bytes(t.image_data)[:t.m_Width * t.m_Height * 2], "<u2")
                             .astype(np.float32).reshape(t.m_Height, t.m_Width))
            else:
                tcache[k] = None
        return tcache[k]

    return prefabs, tex


def _load_stamps(ctx, prefabs, tex, name):
    """Walk one location prefab; return (stamps, sizeInChunks, useSeaLevel, reservedHeight)."""
    stamps = []
    sic = [None]
    usl = [None]
    rh = [None]

    def walk(go, parent, seen, active):
        active = active and (getattr(go, "m_IsActive", True) is not False)
        T = None
        for c in go.m_Components:
            try:
                co = c.read()
                r = co.object_reader
            except Exception:
                continue
            if r.type.name == "Transform":
                T = co
        world = parent if T is None else parent @ trs(T)
        for c in go.m_Components:
            try:
                co = c.read()
                r = co.object_reader
            except Exception:
                continue
            if r.type.name == "MonoBehaviour":
                try:
                    sc = co.m_Script.read()
                except Exception:
                    continue
                if sc.m_ClassName == STAMP_CLASS and active:
                    tt = r.read_typetree(ctx.nodes(sc))
                    t = tex(tt["textureName"])
                    if t is None:
                        continue
                    pos = world[:3, 3].copy()
                    sxv = np.linalg.norm(world[:3, 0])
                    szv = np.linalg.norm(world[:3, 2])
                    syv = np.sign(world[1, 1] or 1.0) * np.linalg.norm(world[:3, 1])
                    yaw = np.degrees(np.arctan2(-world[2, 0], world[0, 0]))
                    stamps.append((t, (pos[0], pos[1], pos[2]), float(yaw), (sxv, syv, szv),
                                   (tt["remap"]["x"], tt["remap"]["y"]), int(tt["blendingMode"])))
                elif sc.m_ClassName == "IslandConfigBehaviour":
                    try:
                        cfg = r.read_typetree(ctx.nodes(sc))
                        sic[0] = cfg.get("sizeInChunks")
                        usl[0] = cfg.get("useSeaLevel")
                        rh[0] = cfg.get("reservedHeight")
                    except Exception:
                        pass
        if T is not None:
            for ch in T.m_Children:
                try:
                    cgo = ch.read().m_GameObject.read()
                except Exception:
                    continue
                pid = cgo.object_reader.path_id
                if pid in seen:
                    continue
                seen.add(pid)
                walk(cgo, world, seen, active)

    walk(prefabs[name].read(), np.eye(4), set(), True)
    return stamps, sic[0], usl[0], rh[0]


def _dune_config():
    bc = json.load(open(os.path.join(DATA, "biome_configs.json")))
    return bc["VoronoiDuneSeaBiomeConfig"]["conf_islandBiome"]["_odin_roots"]["voronoiDunesConfig"]


def bake_all(ctx, targets, inst_dir, out_dir, margin=8.0, dune_seed=1337, dune_amp=1.0, no_dune=False):
    """Bake sand .npz (triangle soup) for each target that has both stamps and an instances file.
    Field is centred on the object extent (from the instances file), which is frame-preserving."""
    os.makedirs(out_dir, exist_ok=True)
    prefabs, tex = _load_env(ctx)
    cfg = None if no_dune else _dune_config()
    for name in targets:
        if name not in prefabs:
            continue
        inst_path = os.path.join(inst_dir, name + ".json")
        if not os.path.exists(inst_path):
            print(f"  [skip sand] {name}: no instances file", flush=True)
            continue
        stamps, sic, use_sea_level, rh_prefab = _load_stamps(ctx, prefabs, tex, name)
        if not stamps or sic is None:
            print(f"  {name}: no stamps / no sizeInChunks", flush=True)
            continue
        inst = json.load(open(inst_path))["instances"]
        oxs = [i["matrix"][0][3] for i in inst]
        ozs = [i["matrix"][2][3] for i in inst]
        if not oxs:
            print(f"  {name}: no placed instances to centre the field", flush=True)
            continue
        ox = (min(oxs) + max(oxs)) / 2.0
        oz = (min(ozs) + max(ozs)) / 2.0
        poi, res, WW, WH = generate(stamps, int(sic), ox, oz)
        reserved = effective_reserved_height(use_sea_level, rh_prefab)

        wx, wz = texel_world_xz(res, WW, WH, ox, oz)
        X, Z = np.meshgrid(wx, wz)
        EPS0 = 0.25
        keep = (poi > EPS0) & (X >= min(oxs) - margin) & (X <= max(oxs) + margin) \
                            & (Z >= min(ozs) - margin) & (Z <= max(ozs) + margin)

        if no_dune:
            dune_dev = 0.0
        else:
            dune_dev = island_dune_dev(X, Z, cfg, seed=dune_seed, amp_scale=dune_amp)
        hm = island_local_terrain(poi, reserved, dune_dev)

        V = np.stack([X, hm.astype(np.float32), Z], -1).astype(np.float32)
        idx = np.arange(res * res).reshape(res, res)
        a = idx[:-1, :-1]
        b = idx[:-1, 1:]
        cc = idx[1:, :-1]
        d = idx[1:, 1:]
        cell = keep[:-1, :-1] | keep[:-1, 1:] | keep[1:, :-1] | keep[1:, 1:]
        m = cell.ravel()
        F = np.concatenate([np.stack([a.ravel()[m], cc.ravel()[m], b.ravel()[m]], -1),
                            np.stack([b.ravel()[m], cc.ravel()[m], d.ravel()[m]], -1)], 0)
        tris = V.reshape(-1, 3)[F]
        np.savez_compressed(os.path.join(out_dir, name + ".npz"), tris=tris.astype(np.float32))
        print(f"  {name}: {len(stamps)} stamps, sic={sic}, res={res}x{res}, "
              f"Y[{hm.min():.1f},{hm.max():.1f}], tris={len(tris)}", flush=True)
