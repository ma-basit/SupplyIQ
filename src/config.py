import os
from pathlib import Path

from dotenv import load_dotenv

# Project directories
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw" / "data"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SQL_DIR = BASE_DIR / "sql"

# Source files
TRAIN_FILE = RAW_DIR / "train.parquet"
EVAL_FILE = RAW_DIR / "eval.parquet"

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# PostgreSQL configuration
DB_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "127.0.0.1"),
    "port": int(os.environ["POSTGRES_PORT"]),
    "dbname": os.environ["POSTGRES_DB"],
    "user": os.environ["POSTGRES_USER"],
    "password": os.environ["POSTGRES_PASSWORD"]
}