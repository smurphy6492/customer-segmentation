"""Project paths and configuration constants."""

from pathlib import Path

# Project root
ROOT_DIR = Path(__file__).parent.parent.parent

# Data directories
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Output
OUTPUT_DIR = ROOT_DIR / "output"
CHARTS_DIR = OUTPUT_DIR / "charts"
DATA_OUT_DIR = OUTPUT_DIR / "data"

# Templates
TEMPLATES_DIR = Path(__file__).parent / "templates"

# Dataset
DATASET_FILENAME = "online_retail_II.xlsx"
DATASET_PATH = RAW_DIR / DATASET_FILENAME

# Analysis parameters
RANDOM_STATE = 42
K_RANGE = range(2, 11)  # Test K=2 through K=10
CHURN_WINDOW_DAYS = 90  # Last N days used to define churn
MIN_TRANSACTIONS = 2  # Minimum transactions to include a customer

# RFM
MONETARY_LOG_TRANSFORM = True
FREQUENCY_LOG_TRANSFORM = True
