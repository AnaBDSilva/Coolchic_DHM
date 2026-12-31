"""Scan DataIn and pair samples with same-day references.
Matching name prefixes restrict candidates when available; ambiguous or missing
matches remain unpaired unless an override applies. Read-only.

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
    """
    Converts a string into a list of lowercase text and integers for natural sorting.

    Args:
        s (str): Input string (typically a filename).

    Returns:
        list: Mixed list of str and int chunks usable as a sort key.
    """
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

def mat_day(path):
    """
    Extracts the creation date from the 116-byte header of a .mat file.

    Args:
        path (str): Path to the .mat file.

    Returns:
        str: Formatted date string (e.g., 'Nov 19 2020'), or '' if not found.
    """
    with open(path, "rb") as f:
        header = f.read(116).decode("latin-1")
    m = re.search(r"Created on: \w{3} (\w{3}) ([ \d]\d) \d\d:\d\d:\d\d (\d{4})", header)
    return f"{m[1]} {int(m[2]):02d} {m[3]}" if m else ""

def ref_prefix(ref):
    """
    Extracts the sample name embedded in a reference filename.

    Example:
        'CellA20xRef1.mat' -> 'CellA20x'
        'Ref1-FiberB.mat'  -> 'FiberB'

    Args:
        ref (str): Reference .mat filename.

    Returns:
        str: Extracted sample name prefix/suffix without separators.
    """
    before, after = re.split("ref", ref[:-4], maxsplit=1, flags=re.I)
    return before.rstrip("_- ") or after.lstrip("0123456789_- ")

def pair_by_day(folder, samples, refs, date_only=False, avoid=""):
    """
    Pairs each sample with a unique reference recorded on the same day.
    If any reference names match the sample prefix, only those references
    are considered; otherwise, all references in the folder are candidates.

    Args:
        folder (str): Directory containing the .mat files.
        samples (list[str]): Sample names (without '.mat' extension).
        refs (list[str]): Candidate reference filenames.
        date_only (bool, optional): If True, ignores name prefixes and matches by date only. Defaults to False.
        avoid (str, optional): Substring to deprioritize when multiple refs share the same day. Defaults to ''.

    Returns:
        tuple:
            - pairs (dict): Mapping of sample name to matched reference filename ('' if ambiguous/missing).
            - problems (list[str]): Descriptions of samples without a unique match.
    """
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
    """
    Walks data_dir, pairs samples with references per folder, and applies OVERRIDES.

    Args:
        data_dir (str): Root input directory to scan.

    Returns:
        dict[str, Category]: Mapping of relative folder key to its Category object.
    """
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
    """
    Prints a readable summary of sample-to-reference pairings, output paths, and problems.

    Args:
        found (dict[str, Category]): Output dictionary from scan().
        out_dir (str): Root output directory used to display target paths.
    """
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