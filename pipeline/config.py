#!/usr/bin/env python3
"""Shared context for the extraction pipeline: game/bundle paths, the IL2CPP TypeTree
generator (loaded once), a bundle loader that DISCOVERS filenames (the Addressables dedup
bundle carries a content hash that changes every game build, so it is matched by glob, not
hard-coded), and the small transform/view-map helpers every stage needs.

Nothing here is game-version-specific except the Unity version string and the set of logical
bundle names — both are declared once, at the top, so a game update is a one-line change.
"""
import os
import glob
import json
import numpy as np

UNITY = "6000.0.40f1"                       # Unity player version (UnityPy typetree namespace)

# Logical bundle names. The dedup bundle is a GLOB — its hash suffix changes per build.
DEDUP_GLOB = "duplicateassetisolation_assets_all_*.bundle"


class Ctx:
    """Holds the resolved game/bundle directories and lazily-built shared resources."""

    def __init__(self, game_dir, bundles_dir, unity=UNITY):
        self.game_dir = os.path.abspath(os.path.expanduser(game_dir))
        self.bundles_dir = os.path.abspath(os.path.expanduser(bundles_dir))
        self.unity = unity
        self._gen = None
        self._nc = {}

    # ---- game files -------------------------------------------------------------------------
    @property
    def dll(self):
        return os.path.join(self.game_dir, "GameAssembly.dll")

    @property
    def meta(self):
        return os.path.join(self.game_dir, "Sand_Data", "il2cpp_data", "Metadata",
                            "global-metadata.dat")

    def check(self):
        """Fail early with a clear message if the game / bundle inputs are missing."""
        problems = []
        if not os.path.isfile(self.dll):
            problems.append(f"GameAssembly.dll not found at {self.dll}")
        if not os.path.isfile(self.meta):
            problems.append(f"global-metadata.dat not found at {self.meta}")
        if not os.path.isdir(self.bundles_dir):
            problems.append(f"bundles directory not found at {self.bundles_dir}")
        else:
            if not glob.glob(os.path.join(self.bundles_dir, DEDUP_GLOB)):
                problems.append(f"no Addressables dedup bundle ({DEDUP_GLOB}) in {self.bundles_dir}")
        if problems:
            raise SystemExit("input check failed:\n  - " + "\n  - ".join(problems) +
                             "\n\nSet --game / --bundles (or $SAND_GAME / $SAND_BUNDLES). See README.md.")

    # ---- IL2CPP typetrees -------------------------------------------------------------------
    @property
    def gen(self):
        if self._gen is None:
            from UnityPy.helpers.TypeTreeGenerator import TypeTreeGenerator
            g = TypeTreeGenerator(self.unity)
            g.load_il2cpp(open(self.dll, "rb").read(), open(self.meta, "rb").read())
            self._gen = g
        return self._gen

    def nodes(self, script, safe=False):
        """TypeTree nodes for a MonoScript (cached). safe=True returns None for classes whose
        typetree can't be generated (used by the proc stage, which probes many component types)."""
        f = (script.m_Namespace + "." if script.m_Namespace else "") + script.m_ClassName
        if f not in self._nc:
            try:
                self._nc[f] = json.loads(self.gen.get_nodes_as_json(script.m_AssemblyName, f))
            except Exception:
                if not safe:
                    raise
                self._nc[f] = None
        return self._nc[f]

    # ---- bundles ----------------------------------------------------------------------------
    def bundle_path(self, name):
        """Resolve a logical bundle name to a file path. The dedup bundle is matched by glob."""
        if name == "DEDUP":
            hits = sorted(glob.glob(os.path.join(self.bundles_dir, DEDUP_GLOB)))
            if not hits:
                raise FileNotFoundError(f"no dedup bundle matching {DEDUP_GLOB} in {self.bundles_dir}")
            return hits[0]
        p = os.path.join(self.bundles_dir, name)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"bundle not found: {p}")
        return p

    def load(self, *names):
        """UnityPy.load the given logical bundle names (see bundle_path)."""
        import UnityPy
        return UnityPy.load(*[self.bundle_path(n) for n in names])


# ---- transform helpers (Unity Transform -> 4x4 local matrix) --------------------------------
def quat_to_mat(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def trs(t):
    """4x4 local TRS matrix from a Unity Transform component."""
    p, q, s = t.m_LocalPosition, t.m_LocalRotation, t.m_LocalScale
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(q.x, q.y, q.z, q.w) @ np.diag([s.x, s.y, s.z])
    M[:3, 3] = [p.x, p.y, p.z]
    return M


# ---- EPB view map (blueprintName -> ViewDataComponent.name) ---------------------------------
def build_view_map(env, ctx):
    """Read every EntityBlueprint (*_epb.prefab) in `env` and map its blueprintName to the
    Addressable address of its renderable prefab (ViewDataComponent.name), or None for
    logic-only blueprints (spawners, audio). Verbatim logic shared by the instances and glb
    stages (was duplicated in island_instances.py and island_glb.py)."""
    from . import odin
    view_of = {}
    for p, o in env.container.items():
        if o.type.name != "GameObject" or not p.endswith("_epb.prefab"):
            continue
        try:
            g = o.read()
        except Exception:
            continue
        for c in g.m_Components:
            co = c.read()
            r = co.object_reader
            if r.type.name != "MonoBehaviour":
                continue
            sc = co.m_Script.read()
            if sc.m_ClassName != "EntityBlueprint":
                continue
            tt = r.read_typetree(ctx.nodes(sc))
            bp = tt.get("blueprintName")
            try:
                parsed = odin.parse(bytes(tt["serializationData"]["SerializedBytes"]))
            except Exception:
                break
            vn = [None]

            def find(n):
                if isinstance(n, dict):
                    if "ViewDataComponent" in str(n.get("$type", "")):
                        vn[0] = n.get("name")
                    for v in n.values():
                        find(v)
                elif isinstance(n, list):
                    for v in n:
                        find(v)
            for root in ("roots", "items"):
                find(parsed.get(root))
            if bp:
                view_of[bp] = vn[0]
            break
    return view_of
