"""Shared helpers for the field functional-response analysis (no I/O at import).

Reads the public ICES stomach download (never executes anything from it). Prey lineage from the
WoRMS classification caches written by earlier notes (cls_<aphia>.json); ids without a cached
lineage are 'U' (unidentified, 23 rows of 187 k).
"""
import json, os

PRED = {"126436": "cod", "126437": "haddock", "126438": "whiting", "127139": "dab",
        "127143": "plaice", "127137": "long_rough_dab", "127136": "witch", "127140": "lemon_sole"}

def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")

def area_of(lat, lon):
    """Kattegat, Skagerrak, NNS, CSNS, Baltic_or_Belts, other (as in earlier notes)."""
    if lat != lat or lon != lon:
        return "na"
    if 55.5 <= lat < 57.75 and 10.3 <= lon <= 13:
        return "Kattegat"
    if lat >= 57.0 and lon <= 13:
        lon_line = 8.6 + (lat - 57.12) * (7.05 - 8.6) / (58.0 - 57.12)
        if lat <= 59.2 and lon >= lon_line:
            return "Skagerrak"
    if lat >= 57.5 and -4 <= lon <= 13:
        return "NNS"
    if 51 <= lat < 57.5 and -4 <= lon <= 9:
        return "CSNS"
    if lon > 13 or (lat < 57.5 and lon > 9):
        return "Baltic_or_Belts"
    return "other"

class Lineage:
    def __init__(self, dirs):
        self.dirs = dirs
        self.cache = {}

    def get(self, aid):
        if aid in self.cache:
            return self.cache[aid]
        out = None
        for w in self.dirs:
            p = os.path.join(w, f"cls_{aid}.json")
            if os.path.exists(p):
                try:
                    d = json.load(open(p))
                except Exception:
                    break
                names = []
                while d:
                    names.append(d.get("scientificname", ""))
                    d = d.get("child")
                out = names
                break
        self.cache[aid] = out
        return out

FISH = {"Actinopterygii", "Actinopteri", "Elasmobranchii", "Chondrichthyes", "Myxini", "Pisces",
        "Teleostei", "Osteichthyes", "Gnathostomata", "Myxinidae", "Vertebrata"}
ZOO = {"Euphausiacea", "Copepoda", "Hyperiidea", "Chaetognatha", "Appendicularia", "Thaliacea",
       "Ctenophora", "Tomopteridae", "Thecosomata", "Limacinidae", "Gymnosomata", "Cladocera"}
PAS = {"Pasiphaeidae", "Sergestidae", "Oplophoridae", "Acanthephyridae", "Luciferidae"}
UNID_INV = {"Crustacea", "Arthropoda", "Malacostraca", "Eucarida", "Multicrustacea", "Eumalacostraca"}

def classify(lin):
    """(pool, sub). pool 'B' = bed prey; sub splits infauna-type vs epifauna-type."""
    if lin is None:
        return "U", "no_lineage"
    s = set(lin); leaf = lin[-1]
    if s & FISH:
        return "F", "fish"
    if "Cephalopoda" in s:
        return "Ceph", "cephalopod"
    if s & PAS:
        return "Pas", "pelagic_shrimp"
    if s & ZOO:
        return "Z", "zoo"
    if {"Nematoda", "Trematoda", "Acanthocephala", "Cestoda", "Plantae", "Chromista", "Bacteria",
        "Monogenea", "Hirudinea"} & s:
        return "drop", "parasite_plant"
    if leaf in UNID_INV:
        return "U", "crust_unid"
    if "Animalia" in s:
        if "Mysida" in s or "Lophogastrida" in s:
            return "B", "mysid"
        if "Crangon" in s or "Crangonidae" in s:
            return "B", "crangonid"
        if "Pandalidae" in s:
            return "B", "pandalid"
        if "Nephrops" in s:
            return "B", "nephrops"
        if "Brachyura" in s or "Anomura" in s:
            return "B", "crab_hermit"
        if "Amphipoda" in s:
            return "B", "amphipod"
        if "Decapoda" in s:
            return "B", "other_decapod"
        if "Isopoda" in s or "Cumacea" in s or "Tanaidacea" in s:
            return "B", "peracarid_other"
        if "Crustacea" in s or "Arthropoda" in s:
            return "B", "other_crust"
        if "Annelida" in s:
            return "B", "polychaete"
        if "Echinodermata" in s:
            return "B", "ophiuroid" if "Ophiuroidea" in s else "other_echinoderm"
        if "Bivalvia" in s:
            return "B", "bivalve"
        if "Mollusca" in s:
            return "B", "other_mollusc"
        return "B", "other_inv"
    return "drop", "nonfood"

# Infauna-type subgroups (sampled by grabs) vs epifauna-type (beam trawl)
INFAUNA_SUBS = {"polychaete", "bivalve", "ophiuroid", "other_echinoderm", "amphipod",
                "peracarid_other", "other_mollusc", "other_inv", "other_crust"}
