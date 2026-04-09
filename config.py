from pathlib import Path

# Base data root — update this if data moves
DATA_ROOT = Path("/mnt/dissertation/Data")

CICIDS_DIR = DATA_ROOT / "MachineLearningCVE"
UNSW_DIR   = DATA_ROOT / "UNSW-NB15_Dataset"

# All CICIDS2017 day files (Monday = benign only, useful as negative class)
CICIDS_FILES = [
    CICIDS_DIR / "Monday-WorkingHours.pcap_ISCX.csv",
    CICIDS_DIR / "Tuesday-WorkingHours.pcap_ISCX.csv",
    CICIDS_DIR / "Wednesday-workingHours.pcap_ISCX.csv",
    CICIDS_DIR / "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    CICIDS_DIR / "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    CICIDS_DIR / "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    CICIDS_DIR / "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    CICIDS_DIR / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]

UNSW_TRAIN = UNSW_DIR / "UNSW_NB15_training-set.csv"
UNSW_TEST  = UNSW_DIR / "UNSW_NB15_testing-set.csv"

# Output directories
OUTPUT_ROOT   = Path(__file__).parent / "outputs"
MODELS_DIR    = OUTPUT_ROOT / "models"
PLOTS_DIR     = OUTPUT_ROOT / "plots"
REPORTS_DIR   = OUTPUT_ROOT / "reports"

for d in (MODELS_DIR, PLOTS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Model hyperparameters
RANDOM_STATE   = 42
TEST_SIZE      = 0.2
K_BEST         = 50
EPOCHS         = 10
BATCH_SIZE     = 32
CV_FOLDS       = 5
CONV_FILTERS   = 32
CONV_KERNEL    = 3
DENSE_UNITS    = 64
