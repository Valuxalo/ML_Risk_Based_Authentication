import os
from pathlib import Path

ENVIRONMENT="cloud"

SUPPORTED_MODELS = [
    "logistic_regression",
    "random_forest",
]
MODEL_NAME=os.getenv("MODEL_NAME", "random_forest")
# =========================
# CLOUD
# =========================

S3_BUCKET = os.getenv("S3_BUCKET", "s3.storage")
S3_PREFIX = f"s3a://{S3_BUCKET}/ato-project"
S3_ENDPOINT = "storage.yandexcloud.net"


if not S3_BUCKET:
    raise ValueError("Не задана переменная S3_BUCKET")

RAW_DATA_PATH = f"s3a://{S3_BUCKET}/raw/rba-dataset.csv"

PARQUET_PATH = f"{S3_PREFIX}/processed/parquet_snappy"
FEATURES_PATH = f"{S3_PREFIX}/processed/ato_features"
SPLITS_PATH = f"{S3_PREFIX}/processed/ato_splits"
SPARK_TEMP_DIR = "/tmp/spark"
SPARK_WAREHOUSE_DIR = "/tmp/spark-warehouse"
MODEL_PATH = f"{S3_PREFIX}/models"
RESULTS_PATH = f"{S3_PREFIX}/results"

