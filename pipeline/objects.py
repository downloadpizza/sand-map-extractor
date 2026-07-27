#!/usr/bin/env python3
"""Interactable-object classification — component-driven, grounded in the EPB component index.

Resolves each placed EntityBlueprint to the concrete "thing" it represents (spawners resolve to
what they spawn) and assigns a display category from the payload's structural components / ItemType
bitfield. Ported verbatim from island_objects.py; only the reference-data loading changed (the
tables now live in the package's data/ dir instead of the repo's extracted/).
"""
import os
import re
import json

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _load(name):
    return json.load(open(os.path.join(DATA, name), encoding="utf-8"))


# ItemType flag enum (dump.cs) -> display category
ITEMTYPE = {
    2: "weapon", 4: "ammo", 8: "ammo", 16: "consumable", 32: "crate", 64: "valuable",
    128: "valuable", 256: "valuable", 512: "armor", 1024: "armor", 2048: "hazard",
    4096: "consumable", 8192: "hazard", 16384: "resource", 32768: "locked", 65536: "key",
    131072: "locked", 262144: "resource", 524288: "resource", 1048576: "resource",
    2097152: "lootbox", 4194304: "lootbox", 8388608: "lootbox", 16777216: "lootbox",
    33554432: "lootbox", 67108864: "lootbox", 134217728: "hazard",
}
CATS = [
    ("weapon",     "Weapons",               "#b44bff"),
    ("ammo",       "Ammo",                  "#6f5cff"),
    ("armor",      "Armor / gear",          "#2f7bff"),
    ("consumable", "Food / medical",        "#33c258"),
    ("resource",   "Resources / energy",    "#b5793a"),
    ("valuable",   "Valuables / money",     "#ffae00"),
    ("crate",      "Containers (storage)",  "#d9a441"),
    ("lootbox",    "Loot boxes (random)",   "#ffd23b"),
    ("locked",     "Locked / alarm boxes",  "#16b9aa"),
    ("key",        "Keys",                  "#19d2b0"),
    ("hazard",     "Hazards / explosives",  "#ff8c1a"),
    ("sand",       "Revealing sand",        "#c2b280"),
    ("door",       "Destructible doors",    "#9aa0a6"),
    ("lockdoor",   "Locked doors (keyed)",  "#d24b6a"),
    ("enemy",      "Enemies / AI spawns",   "#e23b3b"),
    ("turret",     "Turrets",               "#8c1f1f"),
    ("crafting",   "Crafting stations",     "#ff5bc8"),
    ("conveyor",   "Production / conveyor", "#27c7e6"),
    ("mission",    "Mission / extraction",  "#f3f3f3"),
    ("power",      "Switches / power",      "#cbd320"),
]
CAT_INDEX = {k: i for i, (k, _, _) in enumerate(CATS)}
LOCCATS = [["island", "Islands"], ["fort", "Forts"], ["poi", "POIs"], ["event", "Events"]]

IDX = _load("epb_component_index.json")
REG = _load("items_registry.json")["items"]


def set_roster(roster_categories):
    """Install the location roster (category -> [entries]) so loc_label / LOC_CAT work. The roster
    is EXTRACTED fresh from the game each run (roster.py), so it is not a hard-coded catalog."""
    global LOC_CAT
    LOC_CAT = {e["name"]: cat for cat, lst in roster_categories.items() for e in lst}


LOC_CAT = {}


def loc_label(key, names):
    topo = names.get(key, {}).get("toponym")
    if topo:
        return topo
    s = key
    for p in ("loc_event_", "island_", "poi_"):
        if s.startswith(p):
            s = s[len(p):]
            break
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s.replace("_", " ")).strip().title()


# itemType is a BITFIELD; when several flags are set we pick the single most-specific category by
# this priority (first match wins). Classify by COMPONENTS + itemType only — never by name.
ITEMTYPE_PRIORITY = ["key", "locked", "lootbox", "crate", "turret", "weapon", "ammo", "armor",
                     "consumable", "resource", "valuable", "hazard"]


def decode_itemtype(it):
    if not it:
        return None
    cats = {cat for bit, cat in ITEMTYPE.items() if it & bit}
    return next((c for c in ITEMTYPE_PRIORITY if c in cats), None)


def classify_obj(e):
    c = set(e["components"])
    it = e["itemType"]
    # --- structural components first (authoritative; override the itemType bitfield) ---
    if "KeyDataComponent" in c:
        return "key"
    if "DestructibleDoorDataComponent" in c:
        return "door"
    if "DoorDataComponent" in c:
        return "lockdoor" if "LockedComponent" in c else "door"
    if c & {"NavalMineDataComponent", "BombDataComponent"}:
        return "hazard"
    # Sand that buries loot until an event uncovers it. Its own category rather than a hazard:
    # it does not hurt you, it HIDES things, so it wants its own legend row and toggle. Note the
    # component is a bare position marker (RevealingSandComponent : BaseWorldVectorComponent) --
    # the reveal itself is driven by Shared.GameLoop.RevealingSands, not by any field here.
    if "RevealingSandComponent" in c:
        return "sand"
    if "CraftingWorkbenchDataComponent" in c:
        return "crafting"
    if "ProductionLineRecipeComponent" in c:
        return "conveyor"
    if c & {"EnergySwitchDataComponent", "LightSourceGroupSwitchDataComponent"}:
        return "power"
    if "StationaryWeaponDataComponent" in c:
        return "turret"
    if "SpawnerSupervisorDataComponent" in c or any(x.startswith("Ai") for x in c):
        return "enemy"
    if c & {"RadioDataComponent", "ContractPlatformComponent", "RespawnDataComponent",
            "ExtractionPointDataComponent", "ExtractionBoxComponent"}:
        return "mission"
    if "AlarmBoxDataComponent" in c:
        return "locked"
    if "RandomLootContainerDataComponent" in c:
        return "lootbox"
    if "ContainerTypeDataComponent" in c:
        return "crate"
    # --- fall back to the itemType bitfield ---
    return decode_itemtype(it)


def resolve(bp, depth=0):
    """-> (thing_id, category) for the concrete thing this placed blueprint represents."""
    e = IDX.get(bp)
    if not e or depth > 4:
        return None
    c = set(e["components"])
    spawns = e["spawns"]
    if "SpawnerSetDataComponent" in c:                  # random set (loot box, turret set, ...)
        cats = set()
        for t in spawns:
            r = resolve(t, depth + 1)
            if r:
                cats.add(r[1])
        cat = ("lootbox" if cats & {"lootbox", "crate"} else
               "turret" if "turret" in cats else
               (sorted(cats)[0] if cats else "lootbox"))
        return (bp, cat)                                # the set itself is the "thing"
    if "SpawnerDataComponent" in c and spawns:
        return resolve(spawns[0], depth + 1)            # single payload is the thing
    cat = classify_obj(e)
    return (bp, cat) if cat else None


def humanize(n):
    s = n
    for p in ("game_itemSpawner", "game_gameSpawner", "game_ObjectSpawner", "game_spawner",
              "item_Spawner", "game_", "item_", "walker_", "env_"):
        if s.startswith(p):
            s = s[len(p):]
            break
    s = re.sub(r"_M$", "", s).replace("_", " ")
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s)
    eff = next((f"  [{l}]" for t, l in (("LowEffort", "low"), ("MidEffort", "mid"),
                ("HighEffort", "high")) if t in n), "")
    return s.strip().title() + eff


def label_for(thing_id):
    nm = REG.get(thing_id, {}).get("name")
    return nm or humanize(thing_id)
