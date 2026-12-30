# modules/layout.py
import os
from dataclasses import dataclass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR        = os.path.join(PROJECT_ROOT, "data", "DataIn")
DATA_OUT_DIR    = os.path.join(PROJECT_ROOT, "data", "DataOut")
COOLCHIC_DIR    = os.path.join(PROJECT_ROOT, "Cool-Chic")
FIBER_OUT_DIR   = os.path.join(DATA_OUT_DIR, "fiber") # main reconstruction results
RESULTS_DIR     = os.path.join(FIBER_OUT_DIR, "results") # main metrics results
ROI_DIR         = os.path.join(DATA_OUT_DIR, "ROI")
LAMBDAS         = ["1e-1", "1e-2", "1e-3", "1e-4", "1e-5"]
RESULTS_SUBDIRS = ("confidence_interval", "correlation_metrics", "graphs_of_results", "numbers_of_results")

# ---------- the folders inside one fiber's output ----------
@dataclass(frozen=True)
class FiberPaths:
    root: str
    name: str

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

# ---------- one sample type ----------
@dataclass(frozen=True)
class SampleType:
    data_dir: str #where data is (ex: folder where is hologramA.mat)
    ref_file: str #which ref file to use (ex: for FiberA is FiberA_ref)
    out_group: str #folder where resulting files go for that fiber (ex: data/DataOut/fiber/)

GLIC = os.path.join(DATA_DIR, "Fibras_glicerina")

# associates each fiber type to each specific properties like data dir or ref file
SAMPLE_TYPES = {
    "FiberA":     SampleType(os.path.join(GLIC, "FiberA_glicerina"),   "FiberA_ref.mat",    "FiberA_glicerina"),
    "FiberB":     SampleType(os.path.join(GLIC, "FiberB_glicerina"),   "FiberB_ref.mat",    "FiberB_glicerina"),
    "cannabis":   SampleType(os.path.join(GLIC, "cannabis_glicerina"), "cannabis_refg.mat", "cannabis_glicerina"),
    "CF":         SampleType(os.path.join(DATA_DIR, "CF-UB-Novembro"), "Ref-FiberB.mat",    "CF"),
    "CMF":        SampleType(os.path.join(DATA_DIR, "CMF"),            "Ref-FiberA.mat",    "CMF"),
    "Eucalyptus": SampleType(os.path.join(DATA_DIR, "Eucalyptus"),     "FiberERef.mat",     "Eucalyptus"),
    "Pinus":      SampleType(os.path.join(DATA_DIR, "Pinus"),          "FiberDRefAir.mat",  "Pinus"),
}

# ---------- which fibers individually belong to which type ----------
FIBERS = {
    "FiberA":     ["FiberA_1", "FiberA_1_lowerpart", "FiberA_2", "FiberA_3", "FiberA_4"],
    "FiberB":     ["FiberB_0", "FiberB_1", "FiberB_2", "FiberB_3", "FiberB_4"],
    "cannabis":   ["cannabis_1g", "cannabis_2g", "cannabis_3g"],
    "CF":         [f"FiberB{i:03d}" for i in range(1, 10)] + ["FiberB0010"],
    "CMF":        [f"FiberA{i:03d}" for i in range(1, 10)] + ["FiberA0010"],
    "Eucalyptus": [f"FiberE{i:03d}" for i in range(1, 16)],
    "Pinus":      [f"FiberD{i:03d}" for i in range(1, 12)],
}

# get fiber type -> type = TYPE_OF["FiberA_1"] -> print(type) -> "FiberA"
TYPE_OF   = {fib: typeOf for typeOf, fibList in FIBERS.items() for fib in fibList}
# get list of all fibers -> listFib = allFibers 
allFibers = [fib for fibList in FIBERS.values() for fib in fibList]
assert len(TYPE_OF) == len(allFibers), "A fiber name appears twice in FIBERS"

# ---------- give a fiber name, get its paths ----------
def make_paths(fiber, lambdas=LAMBDAS):
    """Creates a specific fiber folder structure and returns the FiberPaths object to allow access to those paths."""
    spec = SAMPLE_TYPES[TYPE_OF[fiber]]
    p = FiberPaths(root=os.path.join(FIBER_OUT_DIR, spec.out_group, fiber), name=fiber)

    folders = [p.hologram, p.reference, p.quant, p.graph3d]
    for l in lambdas:
        folders += p.coolchic_dirs(l)
    folders += [os.path.join(RESULTS_DIR, d) for d in RESULTS_SUBDIRS]

    for d in folders:
        os.makedirs(d, exist_ok=True)
    return p

def input_paths(fiber):
    """Returns the path to the holo.mat file and the ref.mat file"""
    spec = SAMPLE_TYPES[TYPE_OF[fiber]]

    holo_in = os.path.join(spec.data_dir, fiber)
    ref_in = os.path.join(spec.data_dir, spec.ref_file)
    return holo_in, ref_in

def check_inputs(fibers=None):
    """Lists input files that don't exist, so a batch doesn't fail halfway."""
    missing = []
    for spec in SAMPLE_TYPES.values():
        ref = os.path.join(spec.data_dir, spec.ref_file)
        if not os.path.exists(ref):
            missing.append(ref)
    for f in (fibers or allFibers):
        holo, _ = input_paths(f)
        if not os.path.exists(holo + ".mat"):
            missing.append(holo + ".mat")
    print("All found." if not missing else "Missing:\n  " + "\n  ".join(missing))
    return not missing