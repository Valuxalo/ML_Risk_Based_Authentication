from pyspark.sql import SparkSession

from auto_ml_big_data.config import (
    ENVIRONMENT,
    S3_ENDPOINT,
)


def create_spark_session(
    app_name: str = "ATO Detection Pipeline",
) -> SparkSession:
    """
    Создаёт SparkSession для Yandex Managed Spark.

    SparkSession и параметры кластера настраиваются
    средствами Yandex Cloud.
    """

    if ENVIRONMENT != "cloud":
        raise RuntimeError(
            "This Spark session is configured for cloud environment. "
            "Set ENVIRONMENT=cloud."
        )

    spark = (
        SparkSession.builder
        .appName(app_name)
        .getOrCreate()
    )

    # Уровень логирования
    spark.sparkContext.setLogLevel("WARN")

    # Информация о Spark
    print("\n========== CLOUD SPARK SESSION ==========")
    print(f"Environment: {ENVIRONMENT}")
    print(f"Spark version: {spark.version}")
    print(f"Master: {spark.sparkContext.master}")
    print(f"Application ID: {spark.sparkContext.applicationId}")
    print(f"S3 endpoint: {S3_ENDPOINT}")

    print(
        "Shuffle partitions:",
        spark.conf.get("spark.sql.shuffle.partitions"),
    )

    print(
        "Adaptive execution:",
        spark.conf.get("spark.sql.adaptive.enabled"),
    )

    print("\nCloud Spark session created successfully.")

    return spark

def stop_spark_session(spark: SparkSession) -> None:
    """
    Завершает SparkSession после выполнения пайплайна.
    """

    if spark is not None:
        print("\nStopping Spark session...")

        spark.stop()

        print("Spark session stopped successfully.")