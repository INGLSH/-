import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_DIR = os.path.join(BASE_DIR, "train", "train")
TEST_DIR = os.path.join(BASE_DIR, "test", "test1")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR = os.path.join(BASE_DIR, "logs")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.h5")
SUBMISSION_PATH = os.path.join(OUTPUT_DIR, "submission.csv")

IMG_SIZE = (150, 150)
BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
