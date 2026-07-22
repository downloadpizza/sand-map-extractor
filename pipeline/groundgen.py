#!/usr/bin/env python3
"""FAITHFUL port of SAND's biome ground-height generation (the `worldHeight` layer), decompiled from
GameAssembly.dll (Unity 6000.0.40f1, IL2CPP). This is the layer island_heightmap.py kept STUBBING to a
constant (which produced the forbidden flat 195 plane). Every function here is a line-for-line port of the
decompiled body; constants were read out of the binary. Nothing is invented.

Decompiled sources (RVA in GameAssembly.dll, bodies in ghidra/decomp.c):
  SampleVoronoiDunesJob.Execute        0x492AE80   biome dune height = (VoronoiNoise(q).x*height + heightNoise*heightScale)*power
  SamplingUtils.VoronoiNoise           0x4CEB990   -> float3(F1_dist, cellRand, F2_edge); we use F1 (.x)
  SamplingUtils.Rand2dTo2d             0x4925B90   two Rand2dTo1d with dirs (12.9898,78.233),(39.346,11.135)
  SamplingUtils.Rand2dTo1d             0x4925A10   frac(sin(sin(v.x)*dx + sin(v.y)*dy)*143758.55)
  PerlinGenerator.Get                  0x4CA5180   0.9*(unnorm+1)/maxH, clamp>=0    ("GetNormalized")
  PerlinGenerator.GetNormalizedSigned  0x4CA4C30   0.9*(unnorm+1)/maxH - 0.5*maxH
  PerlinGenerator.GetUnNormalized      0x4CA4E30   fractal sum over octaves
  PerlinGenerator.GetOctaveValue       0x4CA4CC0   noiseHeight += cnoise(((pos+off)/scale)*freq)*amp; amp*=persist; freq*=lac
  PerlinGenerator..ctor                0x4CA52E0   seed -> 6 octave offsets via xorshift32; maxH = sum amp^k
  Unity.Mathematics.noise.cnoise(f2)   0x55A6760   classic Gustavson perlin (ported from Unity.Mathematics source)
  MixBiomesJob.Execute                 0x4CE8510   worldHeight = max_biomes(height+globalHeight) + globalHeightOffset(100)

Binary constants (read from GameAssembly.dll): octave offset range +/-100000 (200000,100000); GetNormalized
divisor uses 0.9; Rand hash mult 143758.55; dot-dirs above; VoronoiNoise start dist 10, edge skip 0.1.

CAVEATS (honest): (1) per-point `power` and `elevation` come from upstream biome-point/elevation jobs not ported
here; for a single island in the ISLAND biome interior power->1 and elevation is ~constant (it cancels in the
MixHeights deviation). (2) The PerlinGenerator `seed`s are per-lobby (worldSeed-derived); pick any -> a valid
dune realization, NOT the one from a specific lobby's screenshot (that is unknowable offline)."""
import numpy as np

# ---- binary constants -----------------------------------------------------------------------------
OFF_SCALE = 200000.0     # _UNK_1862c3254
OFF_BIAS  = 100000.0     # _UNK_1862b6c08
NORM_DIV  = 0.9          # _DAT_1862b6964  (GetNormalized: (unnorm+1)/(maxH/0.9))
HASH_MULT = 143758.55    # _UNK_1864caa0c
VORO_START = 10.0        # _DAT_1862b699c  (initial min dist / edge dist)
EDGE_SKIP  = 0.1         # _UNK_1864ae9f0  (skip nearest cell in F2 pass)
DIR1 = (12.9898, 78.233) # Rand2dTo2d dot dir 1
DIR2 = (39.346, 11.135)  # Rand2dTo2d dot dir 2


# ---- Unity.Mathematics.noise.cnoise(float2) -------------------------------------------------------
def _mod289(x):   return x - np.floor(x * (1.0/289.0)) * 289.0
def _permute(x):  return _mod289((x*34.0 + 1.0) * x)
def _fade(t):     return t*t*t*(t*(t*6.0 - 15.0) + 10.0)

def cnoise(Px, Py):
    """Unity.Mathematics classic perlin, vectorised over arrays Px,Py -> ~[-1,1]."""
    Pix = np.floor(Px); Piy = np.floor(Py)
    Pfx = Px - Pix;      Pfy = Py - Piy
    # xyxy / +(0,0,1,1) lattice corners
    ix = _mod289(np.stack([Pix,     Pix+1.0, Pix,     Pix+1.0]))
    iy = _mod289(np.stack([Piy,     Piy,     Piy+1.0, Piy+1.0]))
    fx = np.stack([Pfx,     Pfx-1.0, Pfx,     Pfx-1.0])
    fy = np.stack([Pfy,     Pfy,     Pfy-1.0, Pfy-1.0])
    i = _permute(_permute(ix) + iy)
    gx = 2.0*(i*(1.0/41.0) - np.floor(i*(1.0/41.0))) - 1.0
    gy = np.abs(gx) - 0.5
    tx = np.floor(gx + 0.5)
    gx = gx - tx
    # 4 gradient vecs g[k]=(gx[k],gy[k]); normalise (taylorInvSqrt)
    dgg = gx*gx + gy*gy
    norm = 1.79284291400159 - 0.85373472095314*dgg
    gx = gx*norm; gy = gy*norm
    n = gx*fx + gy*fy                      # dot(g_k, f_k) for k=0..3  -> [n00,n10,n01,n11]
    fxy_x = _fade(Pfx); fxy_y = _fade(Pfy)
    n_x0 = n[0] + fxy_x*(n[1]-n[0])        # lerp(n00,n10,fx)
    n_x1 = n[2] + fxy_x*(n[3]-n[2])        # lerp(n01,n11,fx)
    n_xy = n_x0 + fxy_y*(n_x1-n_x0)
    return 2.3*n_xy


# ---- PerlinGenerator ------------------------------------------------------------------------------
def _xorshift32(u):
    u = np.uint32(u)
    u ^= np.uint32(u << np.uint32(13))
    u ^= np.uint32(u >> np.uint32(17))
    u ^= np.uint32(u << np.uint32(5))
    return np.uint32(u)

def _to_offset(u):
    # ((float)((u>>9)|0x3f800000) - 1.0)*200000 - 100000   -> [-100000,100000)
    bits = np.uint32((np.uint32(u) >> np.uint32(9)) | np.uint32(0x3f800000))
    f = bits.view(np.float32) if isinstance(bits, np.ndarray) else np.float32(np.frombuffer(np.uint32(bits).tobytes(),np.float32)[0])
    return (float(f) - 1.0)*OFF_SCALE - OFF_BIAS

class PerlinGenerator:
    """Ported PerlinGenerator.ctor + Get/GetNormalizedSigned/GetUnNormalized. settings=(scale,octaves,persist,lac)."""
    def __init__(self, seed, settings):
        self.scale, self.octaves, self.persist, self.lac = settings
        self.offsets = []
        s = _xorshift32(np.uint32(seed & 0xFFFFFFFF))   # ctor pre-step: state0 = xorshift(seed)
        amp = 1.0; maxh = 0.0
        for _ in range(max(int(self.octaves), 0)):
            ox = _to_offset(s); s = _xorshift32(s)
            oy = _to_offset(s); s = _xorshift32(s)
            self.offsets.append((ox, oy))
            maxh += amp; amp *= self.persist
        self.maxh = maxh if maxh > 0 else 1.0

    def _unnormalized(self, x, y):
        noise = np.zeros_like(np.asarray(x, np.float64))
        amp = 1.0; freq = 1.0
        for (ox, oy) in self.offsets:
            noise = noise + cnoise(((x+ox)/self.scale)*freq, ((y+oy)/self.scale)*freq)*amp
            amp *= self.persist; freq *= self.lac
        return noise

    def get(self, x, y):
        """PerlinGenerator.Get / SamplingUtils.GetNormalized: 0.9*(unnorm+1)/maxH, clamp>=0."""
        v = (self._unnormalized(x, y) + 1.0) / (self.maxh / NORM_DIV)
        return np.clip(v, 0.0, None)

    def get_normalized_signed(self, x, y):
        """PerlinGenerator.GetNormalizedSigned: 0.9*(unnorm+1)/maxH - 0.5*maxH  (verbatim from decomp)."""
        return (self._unnormalized(x, y) + 1.0) / (self.maxh / NORM_DIV) - self.maxh*0.5


# ---- SamplingUtils.Rand2dTo* + VoronoiNoise -------------------------------------------------------
def _rand2d_to_1d(vx, vy, dx, dy):
    return np.modf(np.sin(np.sin(vx)*dx + np.sin(vy)*dy) * HASH_MULT)[0]   # frac(...)

def _rand2d_to_2d(vx, vy):
    return _rand2d_to_1d(vx, vy, *DIR1), _rand2d_to_1d(vx, vy, *DIR2)

def voronoi_f1(px, py):
    """SamplingUtils.VoronoiNoise -> .x (F1 = distance to nearest jittered site). Vectorised."""
    px = np.asarray(px, np.float64); py = np.asarray(py, np.float64)
    xf = np.floor(px); yf = np.floor(py)
    f1 = np.full(px.shape, VORO_START)
    for i in (-1.0, 0.0, 1.0):
        cx = xf + i
        for j in (-1.0, 0.0, 1.0):
            cy = yf + j
            rx, ry = _rand2d_to_2d(cx, cy)
            dvx = (cx + rx) - px; dvy = (cy + ry) - py
            d = np.sqrt(dvx*dvx + dvy*dvy)
            f1 = np.minimum(f1, d)
    return f1


# ---- SampleVoronoiDunesJob (ISLAND biome height field) --------------------------------------------
def sample_voronoi_dunes(x, z, cfg, seed_base=0, power=1.0):
    """Ported SampleVoronoiDunesJob.Execute for one biome's VoronoiDunesConfig.
       height = (VoronoiNoise(q).x*cfg.height + heightNoise.Get(pos)*cfg.heightScale) * power
       q = (distortionNoise.GetNormalizedSigned(pos)*noiseImpact + pos) / lerp(scaleMinMax, scaleNoise.Get)
    cfg = the _odin_roots['voronoiDunesConfig'] dict. Distinct per-noise seeds keep the layers decorrelated."""
    dn = PerlinGenerator(seed_base + 1, _ns(cfg["distortionNoise"]))
    sn = PerlinGenerator(seed_base + 2, _ns(cfg["scaleNoise"]))
    hn = PerlinGenerator(seed_base + 3, _ns(cfg["heightNoise"])) if cfg["heightNoise"]["octaves"] else None
    smin = float(cfg["scaleMinMax"]["x"]); smax = float(cfg["scaleMinMax"]["y"])
    height = float(cfg["height"]); noiseImpact = float(cfg["noiseImpact"]); heightScale = float(cfg["heightScale"])

    scale = (smax - smin)*np.clip(sn.get(x, z), 0.0, 1.0) + smin
    distort = dn.get_normalized_signed(x, z)
    qx = (distort*noiseImpact + x) / scale
    qz = (distort*noiseImpact + z) / scale
    voro = voronoi_f1(qx, qz)
    hterm = (hn.get(x, z) if hn is not None else 0.0) * heightScale
    return (voro*height + hterm) * power


def _ns(d):
    return (float(d["scale"]), int(d["octaves"]), float(d["persistance"]), float(d["lacunarity"]))


def island_worldheight(x, z, island_cfg, seed=1337, power=1.0, elevation=0.0, global_height_offset=100.0):
    """worldHeight for a cell in the ISLAND biome (WorldConfig.islandBiomes=[9]).
       MixBiomesJob: worldHeight = biome.height + biome.globalHeight + globalHeightOffset.
    For a single island the ISLAND biome dominates; globalHeight=elevation (~const), power~1."""
    h = sample_voronoi_dunes(x, z, island_cfg, seed_base=seed, power=power)
    return h + elevation + global_height_offset


if __name__ == "__main__":
    import json, os, sys
    bc = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "biome_configs.json")))
    cfg = bc["VoronoiDuneSeaBiomeConfig"]["conf_islandBiome"]["_odin_roots"]["voronoiDunesConfig"]
    # sanity: dune field over a 400m patch
    g = np.linspace(-200, 200, 200)
    X, Z = np.meshgrid(g, g)
    d = sample_voronoi_dunes(X, Z, cfg, seed_base=int(sys.argv[1]) if len(sys.argv)>1 else 1337)
    print(f"ISLAND dune field over 400m: min={d.min():.2f} max={d.max():.2f} mean={d.mean():.2f} std={d.std():.2f}")
