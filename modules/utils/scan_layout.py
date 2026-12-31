"""Scan DataIn and pair each sample with its reference (same day, then same name). Read-only.

Usage: python scan_layout.py [data/DataIn]
"""
import os, re, sys
from dataclasses import dataclass

IGNORE = {"Backup", "Calibration_MO20x"}
# Exceções específicas, uma entrada por pasta:
#   "ref": "name.mat"  -> força esta referência para toda a pasta
#   "date_only": True  -> ignora os nomes e associa os ficheiros pela data
#   "avoid": "Bg"      -> se houver várias referências na mesma data, evita as que contêm este texto
OVERRIDES = {
    "Fibers/ObjetivaMicro10x/CF-UB":         {"date_only": True, "avoid": "Bg"},
    "Fibers/ObjetivaMicro10x/CF-UB-Junho":   {"date_only": True, "avoid": "Bg"},
    "Fibers/ObjetivaMicro10x/Pinus":         {"ref": "FiberDRefAir.mat"}, 
    "Cells/Cell1uM_MO20x":                   {"ref": "CellA20xRef.mat"},   # usa esta referência mesmo que a data seja diferente
}

@dataclass(frozen=True)
class Category:
    key: str          # caminho relativo a DataIn
    data_dir: str
    pairs: dict       # nome da amostra -> ficheiro de referência ("" se não for possível decidir)
    problems: tuple

def natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def mat_day(path):
    """Day written in the .mat header, e.g. 'Nov 19 2020' ("" if there is none)."""
    with open(path, "rb") as f:
        header = f.read(116).decode("latin-1")
    m = re.search(r"Created on: \w{3} (\w{3}) ([ \d]\d) \d\d:\d\d:\d\d (\d{4})", header)
    return f"{m[1]} {int(m[2]):02d} {m[3]}" if m else ""

def ref_prefix(ref):
    """The sample name inside a ref name: what comes before 'ref', or after it if 'ref' is at the front.
    'CellA20xRef1.mat' -> 'CellA20x', 'Ref1-FiberB.mat' -> 'FiberB'."""
    before, after = re.split("ref", ref[:-4], maxsplit=1, flags=re.I)
    return before.rstrip("_- ") or after.lstrip("0123456789_- ")

def pair_by_day(folder, samples, refs, date_only=False, avoid=""):
    days = {r: mat_day(os.path.join(folder, r)) for r in refs}
    pairs, problems = {}, []
    for name in samples:
        day = mat_day(os.path.join(folder, name + ".mat"))
        # Dá prioridade a referências com um nome correspondente; caso contrário, pode usar qualquer referência.
        named = [] if date_only else [r for r in refs if ref_prefix(r) and name.startswith(ref_prefix(r))]
        same = [r for r in (named or refs) if day and days[r] == day]
        if avoid:
            same = [r for r in same if avoid not in r] or same   # Continua a usar a referência se for a única disponível.
        pairs[name] = same[0] if len(same) == 1 else ""
        if len(same) != 1:
            problems.append(f"{name} ({day or 'no date'}): {len(same)} matching refs on that day {same}")
    return pairs, problems

def scan(data_dir):
    found = {}
    for folder, subdirs, files in os.walk(data_dir):
        subdirs[:] = sorted(d for d in subdirs if d not in IGNORE)
        mats = sorted((f for f in files if f.endswith(".mat")), key=natural)
        if not mats:
            continue
        key = os.path.relpath(folder, data_dir).replace(os.sep, "/")
        rules = OVERRIDES.get(key, {})
        forced = rules.get("ref")
        refs = [f for f in mats if "ref" in f.lower() or f == forced]
        samples = [f[:-4] for f in mats if f not in refs]
        if not forced:
            pairs, problems = pair_by_day(folder, samples, refs,
                                          rules.get("date_only", False), rules.get("avoid", ""))
        elif forced in mats:
            pairs, problems = dict.fromkeys(samples, forced), []
        else:
            pairs, problems = dict.fromkeys(samples, ""), [f"forced ref not found: {forced}"]
        found[key] = Category(key, folder, pairs, tuple(problems))
    return found

def show_plan(found, out_dir):
    for c in found.values():
        print(f"\n[{'!!' if c.problems else 'OK'}] {c.key}: {len(c.pairs)} samples")
        print(f"  output -> {out_dir}/{c.key}/<sample>/")
        for ref in sorted({r for r in c.pairs.values() if r}, key=natural):
            names = [n for n, r in c.pairs.items() if r == ref]
            print(f"  {ref}: {', '.join(names)}")
        for p in c.problems:
            print(f"  ? {p}")

if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "DataIn")
    if not os.path.isdir(data_dir):
        sys.exit(f"Folder not found: {data_dir}")
    show_plan(scan(data_dir), os.path.join("data", "DataOut"))