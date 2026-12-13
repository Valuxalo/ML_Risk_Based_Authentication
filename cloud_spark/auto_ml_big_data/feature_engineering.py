from pathlib import Path
from pyspark.sql import functions as F
from pyspark.sql import DataFrame, SparkSession

from auto_ml_big_data.spark_session import create_spark_session, stop_spark_session
from auto_ml_big_data.config import (
    PARQUET_PATH,
    FEATURES_PATH,
)


def create_features(df: DataFrame) -> DataFrame:
    """
    Формирование признаков для модели прогнозирования ATO.
    """

    # 1. Временные признаки
    df = (
        df
        .withColumn(
            "login_hour",
            F.hour("Login Timestamp")
        )
        .withColumn(
            "login_day_of_week",
            F.dayofweek("Login Timestamp")
        )
        .withColumn(
            "login_month",
            F.month("Login Timestamp")
        )
        .withColumn(
            "login_year",
            F.year("Login Timestamp")
        )
    )

    # 2. Признак отсутствия RTT
    df = df.withColumn(
        "rtt_missing",
        F.when(
            F.col("Round-Trip Time [ms]").isNull(),
            1
        ).otherwise(0)
    )

    # 3. Формирование итогового набора признаков
    features_df = df.select(
        F.col("login_hour"),
        F.col("login_day_of_week"),
        F.col("login_month"),
        F.col("login_year"),

        F.col("Round-Trip Time [ms]").alias("rtt"),
        F.col("rtt_missing"),

        F.coalesce(
            F.col("Country"),
            F.lit("__MISSING__")
        ).alias("country"),

        F.coalesce(
            F.col("Region"),
            F.lit("__MISSING__")
        ).alias("region"),

        F.coalesce(
            F.col("ASN").cast("string"),
            F.lit("__MISSING__")
        ).alias("asn"),

        F.coalesce(
            F.col("Browser Name and Version"),
            F.lit("__MISSING__")
        ).alias("browser"),

        F.coalesce(
            F.col("OS Name and Version"),
            F.lit("__MISSING__")
        ).alias("os"),

        F.coalesce(
            F.col("Device Type"),
            F.lit("__MISSING__")
        ).alias("device_type"),

        F.col("Is Account Takeover")
        .cast("double")
        .alias("label")
    )

    # 4. Удаляем записи без целевой переменной
    features_df = features_df.filter(
        F.col("label").isNotNull()
    )

    return features_df

def analyze_ato_by_month(spark: SparkSession):
    """
    Анализ распределения ATO-событий по месяцам.
    """

    print("\n========== ATO DISTRIBUTION BY MONTH ==========")

    df = spark.read.parquet(str(PARQUET_PATH))

    monthly_stats = (
        df
        .groupBy("login_year", "login_month")
        .agg(
            F.count("*").alias("total_records"),
            F.sum("label").alias("ato_count")
        )
        .withColumn(
            "ato_rate_percent",
            F.round(
                F.col("ato_count") / F.col("total_records") * 100,
                6
            )
        )
        .orderBy("login_year", "login_month")
    )

    monthly_stats.show(30, truncate=False)

    print("\n========== TOTAL ATO ==========")

    df.groupBy("label").count().show()

    return monthly_stats

def run_feature_engineering(
    spark: SparkSession,
    input_path: Path = PARQUET_PATH,
    output_path: Path = FEATURES_PATH
) -> DataFrame:

    print("\n========== FEATURE ENGINEERING ==========")

    # Чтение исходных Parquet-данных
    print("\nLoading Parquet data...")

    df = spark.read.parquet(str(input_path))

    # Формирование признаков
    print("Creating features...")

    features_df = create_features(df)

    # Вывод схемы
    print("\n========== FEATURE SCHEMA ==========")

    features_df.printSchema()

    # Вывод физического плана
    print("\n========== PHYSICAL PLAN ==========")

    features_df.explain(mode="formatted")

    # Сохранение результата
    print("\nSaving engineered dataset...")

    (
        features_df.write
        .mode("overwrite")
        .option("compression", "snappy")
        .parquet(str(output_path))
    )

    print(f"\nOutput path: {output_path}")
    print("Number of records:", features_df.count())

    print("\nTarget distribution:")
    features_df.groupBy("label").count().show()

    print("\nNumber of columns:", len(features_df.columns))

    print("\nColumns:", features_df.columns)
    print("\nFeature engineering completed.")

    return features_df

def main():
    spark = None
    try:
        spark = create_spark_session(
            app_name="FeatureEngineering"
        )

        run_feature_engineering(spark)
        analyze_ato_by_month(spark)

    finally:
        stop_spark_session(spark)


if __name__ == "__main__":
    main()