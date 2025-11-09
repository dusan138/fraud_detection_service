import os

DB_USER = os.getenv("POSTGRES_USER", "user")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD", "pass123")
DB_NAME = os.getenv("POSTGRES_DB", "fraud_detection_db")
DB_HOST = os.getenv("DB_HOST", "db")
DB_PORT = os.getenv("DB_PORT", "5432")

DATABASE_URL = "postgresql+asyncpg://"\
    f"{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

POOL_SIZE = int(os.getenv("DB_POOL_SIZE", 10))

RANDOM_STATE = int(os.getenv("RANDOM_STATE", 42))
PROB_THRESHOLD = float(os.getenv("PROB_THRESHOLD", .5))
