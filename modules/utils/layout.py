# modules/utils/layout.py
import os
from difflib import get_close_matches
from dataclasses import dataclass

from modules.utils.scan_layout import scan

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR        = os.path.join(PROJECT_ROOT, "data", "DataIn")
DATA_OUT_DIR    = os.path.join(PROJECT_ROOT, "data", "DataOut")
COOLCHIC_DIR    = os.path.join(PROJECT_ROOT, "Cool-Chic")
FIBER_OUT_DIR   = DATA_OUT_DIR                                
RESULTS_DIR     = os.path.join(DATA_OUT_DIR, "results")       
ROI_DIR         = os.path.join(DATA_OUT_DIR, "ROI")
LAMBDAS         = ["1e-1", "1e-2", "1e-3", "1e-4", "1e-5"]
RESULTS_SUBDIRS = ("confidence_interval", "correlation_metrics", "graphs_of_results", "numbers_of_results")

# ---------- dados das amostras existentes na pasta DataIn ----------
# O ID de uma amostra é "<categoria>/<nome>", por exemplo "Fibers/ObjetivaMicro10x/CMF/FiberA001",
CATEGORIES = scan(DATA_DIR)

FIBERS    = {key: [f"{key}/{name}" for name in c.pairs] for key, c in CATEGORIES.items()}
TYPE_OF   = {sid: key for key, ids in FIBERS.items() for sid in ids}
allFibers = list(TYPE_OF)

# ---------- as pastas de saída de uma amostra ----------
@dataclass(frozen=True)
class FiberPaths:
    """
    Stores output path metadata for a single sample and builds its subdirectory paths.

    Attributes:
        root (str): Sample root directory inside DATA_OUT_DIR.
        name (str): Sample filename stem (without category prefix).
        id (str): Full sample identifier ('<category>/<name>').
    """
    root: str
    name: str
    id: str

    @property
    def intensity_filename(self):
        safe_id = self.id.replace("/", "__").replace(os.sep, "__")
        return f"{safe_id}_intensity.npy"

    @property
    def hologram(self): return os.path.join(self.root, "hologram")
    @property
    def reference(self): return os.path.join(self.root, "reference")
    @property
    def quant(self): return os.path.join(self.root, "quant_methods")
    @property
    def graph3d(self): return os.path.join(self.root, "3Dgraph")

    def coolchic(self, lmbda):
        return os.path.join(self.root, "coolchic", f"lmbda_{lmbda}")

    def coolchic_dirs(self, lmbda):
        base = self.coolchic(lmbda)
        return [base] + [os.path.join(base, d)
                            for d in ("logs_real", "logs_imag", "phase", "3D")]

def _validate_sample_id(sample_id):
    """
    Validates that sample_id is a known string ID in TYPE_OF.

    Args:
        sample_id (str): Full sample identifier to validate.

    Raises:
        TypeError: If sample_id is not a string.
        KeyError: If sample_id is not found in TYPE_OF (includes close-match hints).
    """
    if not isinstance(sample_id, str):
        raise TypeError(
            f"Sample ID must be a string, got {type(sample_id).__name__}: {sample_id!r}"
        )
    if sample_id not in TYPE_OF:
        suggestions = get_close_matches(sample_id, allFibers, n=3, cutoff=0.4)
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        example = allFibers[0] if allFibers else "<category>/<folder>/<sample>"
        raise KeyError(
            f"Unknown sample ID {sample_id!r}. Use a full ID from allFibers or "
            f"FIBERS[category], e.g. {example!r}.{hint}"
        )

# ---------- recebe o ID de uma amostra e devolve os respetivos caminhos ----------
def make_paths(sample_id, lambdas=LAMBDAS):
    """
    Creates the output directory tree for a sample and returns its FiberPaths object.

    Args:
        sample_id (str): Full sample identifier.
        lambdas (list[str], optional): Cool-Chic lambda values to create subfolders for. Defaults to LAMBDAS.

    Returns:
        FiberPaths: Dataclass containing the sample's output paths.
    """
    _validate_sample_id(sample_id)
    p = FiberPaths(
        root=os.path.join(DATA_OUT_DIR, sample_id),
        name=os.path.basename(sample_id),
        id=sample_id,
    )

    folders = [p.hologram, p.reference, p.quant, p.graph3d]
    for l in lambdas:
        folders += p.coolchic_dirs(l)
    folders += [os.path.join(RESULTS_DIR, d) for d in RESULTS_SUBDIRS]
    folders.append(os.path.join(ROI_DIR, "intensity"))

    for d in folders:
        os.makedirs(d, exist_ok=True)
    return p

def input_paths(sample_id):
    """
    Returns the input hologram path (without '.mat') and its paired reference path (with '.mat').

    Args:
        sample_id (str): Full sample identifier.

    Returns:
        tuple:
            - hologram_path (str): Path to the hologram file without the '.mat' extension.
            - ref_path (str): Full path to the paired reference '.mat' file.

    Raises:
        ValueError: If no reference file was paired for the sample.
    """
    _validate_sample_id(sample_id)
    category = CATEGORIES[TYPE_OF[sample_id]]
    name = os.path.basename(sample_id)
    ref = category.pairs[name]
    if not ref:
        raise ValueError(f"No reference decided for {sample_id}. Run scan_layout.py to see why.")
    return os.path.join(category.data_dir, name), os.path.join(category.data_dir, ref)

def check_inputs(fibers=None):
    """
    Validates selected sample IDs and verifies that their hologram and reference files exist.

    Args:
        fibers (iterable[str], optional): Sample IDs to check. Checks allFibers if None.

    Returns:
        bool: True if all selected samples and files are valid; False otherwise.
    """
    if not allFibers:
        print(f"No samples found in {DATA_DIR}")
        return False

    samples = allFibers if fibers is None else list(fibers)
    if not samples:
        print("No samples selected. Pass one or more IDs from allFibers or FIBERS[category].")
        return False

    unknown = [sample for sample in samples if sample not in TYPE_OF]
    if unknown:
        example = allFibers[0]
        print(
            "Unknown sample ID(s):\n  "
            + "\n  ".join(repr(sample) for sample in unknown)
            + f"\nUse full IDs from allFibers or FIBERS[category], e.g. {example!r}."
        )
        return False

    problems = []
    for sample in samples:
        category = CATEGORIES[TYPE_OF[sample]]
        name = os.path.basename(sample)
        hologram = os.path.join(category.data_dir, name + ".mat")
        reference = category.pairs[name]
        if not reference:
            problems.append(f"{sample}: no reference could be paired; run scan_layout.py.")
            continue
        if not os.path.isfile(hologram):
            problems.append(f"{sample}: hologram file is missing: {hologram}")
        reference_path = os.path.join(category.data_dir, reference)
        if not os.path.isfile(reference_path):
            problems.append(f"{sample}: reference file is missing: {reference_path}")

    if problems:
        print("Input validation failed:\n  " + "\n  ".join(problems))
        return False

    print("All selected samples and input files found.")
    return True