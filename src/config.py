from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_RAW_PATH = DATA_RAW_DIR / "dataset_B_05_2020.csv"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_DIR = RESULTS_DIR / "models"
FIGURES_DIR = RESULTS_DIR / "figures"
CONFUSION_MATRIX_DIR = RESULTS_DIR / "confusion_matrices"
FEATURE_IMPORTANCE_DIR = RESULTS_DIR / "feature_importance"
REPORT_FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
RANDOM_STATE = 42
TEST_SIZE = 0.2
POSITIVE_LABEL = 1
# Cascade configuration
CASCADE_VALIDATION_SIZE = 0.2
CASCADE_CANDIDATE_THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
CASCADE_PERMITTED_RECALL_DROP = 0.01
CASCADE_PERMITTED_MACRO_F1_DROP = 0.01

for path in [DATA_RAW_DIR, DATA_PROCESSED_DIR, RESULTS_DIR, MODEL_DIR, FIGURES_DIR, CONFUSION_MATRIX_DIR, FEATURE_IMPORTANCE_DIR, REPORT_FIGURES_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# Ensure results subpaths for cascade outputs
(RESULTS_DIR / "cascade_outputs").mkdir(parents=True, exist_ok=True)
