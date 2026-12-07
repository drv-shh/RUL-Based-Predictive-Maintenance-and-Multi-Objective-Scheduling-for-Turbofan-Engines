"""All project settings in one place.

Settings marked ASSUMPTION are NOT from NASA or the paper: they are invented
experiment inputs (see docs/review_and_decisions.md). Change them here only.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# ---------------- Stage A: RUL prediction (modelling choices) ----------------
DATASET = "FD001"          # FD001..FD004 are all loadable
SEED = 42
VAL_FRACTION = 0.2         # share of TRAINING engines held out for validation
WINDOW_LENGTH = 30         # L; the sweep in train_models.py can change this (see results/)
RUL_CAP = 125              # R_max used for the capped training target
N_OPERATING_CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
CONSTANT_FEATURE_MAX_UNIQUE = 5   # a column with <= this many distinct values is dropped

# Deep-model training settings
BATCH_SIZE = 128
MAX_EPOCHS = 60
PATIENCE = 8               # early-stopping patience (epochs), measured on validation RMSE
LEARNING_RATE = 1e-3
TORCH_THREADS = 1          # CPU threads for PyTorch (this machine has 2 cores)
DEEP_SEEDS = [0, 1, 2]     # several seeds, so we can see run-to-run noise

# ---------------- Stage B: maintenance scheduling (ALL ASSUMPTIONS) ----------------
FLEET_SIZE = 20            # per Step 5, section 5.8
FLEET_SEED = 42            # which 20 test engines are drawn
ALPHA = 1.0                # scheduling time units per engine cycle (1 unit = 1 cycle)
SAFETY_BUFFER = 5          # b_i in cycles, same for every engine
N_RESOURCES = 3            # K identical maintenance resources
DURATION_CHOICES = [2, 3, 4, 5, 6]   # p_i drawn from this list (seeded)
FIXED_COST_PER_UNIT_TIME = 50.0      # m_i = this * p_i
UNUSED_LIFE_COST = 10.0              # e_i, cost per unit of unused life
N_EPSILON_POINTS = 8       # number of epsilon values between the two extreme solutions
SOLVER_TIME_LIMIT = 20     # seconds per MILP solve
MIP_GAP = 0.01             # accepted relative optimality gap (the gap actually reached is recorded)
SOLVER_THREADS = 1
SYMMETRY_BREAKING = True   # job i may only use resources k <= i (identical resources)
