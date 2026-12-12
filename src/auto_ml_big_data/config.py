import os
from pathlib import Path

AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")

ENVIRONMENT = os.getenv("ENVIRONMENT", "local")

# =========================
# LOCAL
# =========================

def find_project_root():
    current_dir = Path.cwd()
    for path in [current_dir, *current_dir.parents]:
            if (path / "pyproject.toml").exists():
                return path

    raise FileNotFoundError(
        "Не удалось найти pyproject.toml в текущей директории или родительских папках."
        )

ROOT_DIR = find_project_root()

LOCAL_WORK_DIR = str(
    ROOT_DIR / "spark-work" / "data"
)

SUPPORTED_MODELS = [
    "logistic_regression",
    "random_forest",
]
MODEL_NAME="logistic_regression"
# =========================
# CLOUD
# =========================

S3_BUCKET = os.getenv("S3_BUCKET", "")
S3_PREFIX = f"s3a://{S3_BUCKET}/ato-project"
S3_ENDPOINT = "storage.yandexcloud.net"

if ENVIRONMENT == "local":

    RAW_DATA_PATH = str(ROOT_DIR / "raw" / "rba-dataset.csv")

    PARQUET_PATH = str(LOCAL_WORK_DIR / "parquet_snappy")
    FEATURES_PATH = str(LOCAL_WORK_DIR / "ato_features")
    SPLITS_PATH = str(LOCAL_WORK_DIR / "ato_splits")
    LOCAL_SPARK_TEMP_DIR = str(LOCAL_WORK_DIR / "tmp")
    LOCAL_SPARK_WAREHOUSE_DIR = str(LOCAL_WORK_DIR / "warehouse")

    MODEL_PATH = str(
        ROOT_DIR / "spark-work" / "models" / "logistic_regression" / "model"
)

    RESULTS_PATH = str(LOCAL_WORK_DIR / "results")

elif ENVIRONMENT == "cloud":

    if not S3_BUCKET:
        raise ValueError("Не задана переменная S3_BUCKET")

    RAW_DATA_PATH = f"s3a://{S3_BUCKET}/raw/rba-dataset.csv"

    PARQUET_PATH = f"{S3_PREFIX}/processed/parquet_snappy"
    FEATURES_PATH = f"{S3_PREFIX}/processed"
    SPLITS_PATH = f"{S3_PREFIX}/processed/ato_splits"
    SPARK_TEMP_DIR = "/tmp/spark"
    SPARK_WAREHOUSE_DIR = "/tmp/spark-warehouse"
    MODEL_PATH = f"{S3_PREFIX}/models/logistic_regression/model"

    RESULTS_PATH = f"{S3_PREFIX}/results"

else:
    raise ValueError(f"Неизвестное окружение: {ENVIRONMENT}")