"""Shared paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "Datasets"  # Datasets/<person>/<any image files>
DATA_DIR = ROOT / "data"
NPZ_PATH = DATA_DIR / "faces_64.npz"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.keras"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

IMG_SIZE = 64
CHANNELS = 1
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
FACE_CROP = True  # False if the images are already face crops

# Folder names in Datasets/. Order sets the labels 0, 1, 2. Empty: use every folder.
PEOPLE = []

# Split: each person's images (in name order) are cut into BLOCKS blocks.
# Each block: train, then val, then test. GAP images between parts are dropped.
VAL_SHARE = 0.15
TEST_SHARE = 0.15
BLOCKS = 4
GAP = 5

SEED = 42

# Model
CONV_FILTERS = (32, 64, 128)
DENSE_UNITS = 128
DROPOUT = 0.5

# Training
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
