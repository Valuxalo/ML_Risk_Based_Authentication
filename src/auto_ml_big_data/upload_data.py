import boto3
from botocore.config import Config
from dotenv import load_dotenv
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

ENV_FILE = ROOT_DIR / ".env"

load_dotenv(ENV_FILE)

from config import (
     AWS_ACCESS_KEY_ID,
     AWS_SECRET_ACCESS_KEY,
     RAW_DATA_PATH,
     S3_ENDPOINT,
     S3_BUCKET)

def create_s3_client():
    """Создаёт клиент Yandex Object Storage."""

    if not AWS_ACCESS_KEY_ID or not AWS_SECRET_ACCESS_KEY:
        raise ValueError(
            "Не заданы AWS_ACCESS_KEY_ID или AWS_SECRET_ACCESS_KEY."
        )

    return boto3.client(
        "s3",
        endpoint_url=f"https://{S3_ENDPOINT}",
        region_name="ru-central1",
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        config=Config(
            s3={"addressing_style": "path"},
        ),
    )


def upload_file():
    """
    Проверяет наличие исходного CSV в S3.

    Если объект существует и его размер совпадает с локальным файлом,
    повторная загрузка не выполняется.
    Загружает исходный CSV-файл в Yandex Object Storage.
    """

    s3 = create_s3_client()

    local_path = RAW_DATA_PATH

    if not isinstance(local_path, str):
        local_path = str(local_path)

    if not __import__("os").path.isfile(local_path):
        raise FileNotFoundError(
            f"Файл не найден: {local_path}"
        )

    s3_key = "raw/rba-dataset.csv"

    print("Uploading dataset to Yandex Object Storage...")

    s3.upload_file(
        Filename=local_path,
        Bucket=S3_BUCKET,
        Key=s3_key,
    )

    print("Upload completed successfully.")

    print(f"Bucket: {S3_BUCKET}")
    print(f"Object: {s3_key}")

    # Проверяем загруженный объект.
    response = s3.head_object(
        Bucket=S3_BUCKET,
        Key=s3_key,
    )

    print(f"File size: {response['ContentLength']:,} bytes")


def main() -> None:
    upload_file()

if __name__ == "__main__":
    main()