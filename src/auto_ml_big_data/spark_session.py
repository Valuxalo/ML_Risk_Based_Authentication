import os
from pathlib import Path

from dotenv import load_dotenv
from pyspark.sql import SparkSession

# Загружаем переменные окружения до импорта config.py
ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

from auto_ml_big_data.config import (
    ENVIRONMENT,
    SPARK_TEMP_DIR,
    SPARK_WAREHOUSE_DIR,
    S3_ENDPOINT,
    AWS_ACCESS_KEY_ID,
    AWS_SECRET_ACCESS_KEY,
)


def create_spark_session(
    app_name: str = "AccountTakeoverDetection",
    master: str | None = None,
) -> SparkSession:
    """
    Создание SparkSession для локального или облачного запуска.
    """

    builder = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
    )

    # ========================================================
    # LOCAL ENVIRONMENT
    # ========================================================

    if ENVIRONMENT == "local":

        Path(SPARK_TEMP_DIR).mkdir(parents=True, exist_ok=True)
        Path(SPARK_WAREHOUSE_DIR).mkdir(parents=True, exist_ok=True)

        builder = (
            builder
            .master(master or "local[2]")
            .config("spark.local.dir", str(SPARK_TEMP_DIR))
            .config(
                "spark.sql.warehouse.dir",
                str(SPARK_WAREHOUSE_DIR),
            )
            .config("spark.sql.shuffle.partitions", "4")
        )

    # ========================================================
    # CLOUD ENVIRONMENT
    # ========================================================

    elif ENVIRONMENT == "cloud":

        builder = (
            builder
            .config("spark.local.dir", str(SPARK_TEMP_DIR))
            .config(
                "spark.sql.warehouse.dir",
                str(SPARK_WAREHOUSE_DIR),
            )
            .config("spark.sql.shuffle.partitions", "200")
        )

        # S3A configuration
        s3a_config = {
            "spark.hadoop.fs.s3a.impl":
                "org.apache.hadoop.fs.s3a.S3AFileSystem",

            "spark.hadoop.fs.s3a.endpoint":
                S3_ENDPOINT,

            "spark.hadoop.fs.s3a.endpoint.region":
                "ru-central1",

            "spark.hadoop.fs.s3a.path.style.access":
                "true",

            "spark.hadoop.fs.s3a.connection.ssl.enabled":
                "true",

            "spark.hadoop.fs.s3a.aws.credentials.provider":
                "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
        }

        for key, value in s3a_config.items():
            builder = builder.config(key, value)

    # Создание SparkSession
    spark = builder.getOrCreate()

    # ========================================================
    # S3A AUTHENTICATION
    # ========================================================

    if ENVIRONMENT == "cloud":

        hadoop_conf = (
            spark.sparkContext
            ._jsc
            .hadoopConfiguration()
        )

        hadoop_conf.set(
            "fs.s3a.access.key",
            AWS_ACCESS_KEY_ID,
        )

        hadoop_conf.set(
            "fs.s3a.secret.key",
            AWS_SECRET_ACCESS_KEY,
        )

    spark.sparkContext.setLogLevel("WARN")

    print("\n========== SPARK SESSION ==========")
    print(f"Environment: {ENVIRONMENT}")
    print(f"Spark version: {spark.version}")
    print(f"Master: {spark.sparkContext.master}")
    print(
        "Application ID:",
        spark.sparkContext.applicationId,
    )

    if ENVIRONMENT == "cloud":
        print(f"S3 endpoint: {S3_ENDPOINT}")

    print("\nSpark session created successfully.")

    return spark


def stop_spark_session(spark: SparkSession) -> None:
    """
    Остановка SparkSession.
    """

    if spark is not None:
        spark.stop()
        print("\nSpark session stopped.")