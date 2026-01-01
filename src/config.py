import os

# Data parameters
VOCAB_SIZE = 10000
MAX_LEN = 200
EMBEDDING_DIM = 128
OOV_TOKEN = "<OOV>"
TRUNC_TYPE = "post"
PADDING_TYPE = "post"

# Training parameters
EPOCHS = 5
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "sentiment_model.h5")
TOKENIZER_PATH = os.path.join(MODELS_DIR, "tokenizer.pickle")

# Make sure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
