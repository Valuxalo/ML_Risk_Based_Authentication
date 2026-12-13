from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from auto_ml_big_data.config import (
    FEATURES_PATH,
    SPLITS_PATH
)

from auto_ml_big_data.spark_session import stop_spark_session, create_spark_session

def assign_split(df: DataFrame) -> DataFrame:
    """
    Разделение данных по временным границам.
    """
    return df.withColumn(
        "split",
        F.when(
            (F.col("login_year") == 2020)
            & (F.col("login_month").between(2, 7)),
            "train"
        )
        .when(
            (F.col("login_year") == 2020)
            & (F.col("login_month").between(8, 9)),
            "validation"
        )
        .when(
            (F.col("login_year") == 2020)
            & (F.col("login_month").between(10, 11)),
            "test"
        )
        .when(
            (
                (F.col("login_year") == 2020)
                & (F.col("login_month") == 12)
            )
            | (
                (F.col("login_year") == 2021)
                & (F.col("login_month").between(1, 2))
            ),
            "holdout"
        )
        .otherwise("unassigned")
    )


def run_data_split(
    spark: SparkSession,
    input_path: str | Path = FEATURES_PATH,
    output_path: str | Path = SPLITS_PATH,
) -> DataFrame:
    
    print("\n========== DATA SPLITTING ==========")

    # 1. Загрузка подготовленных признаков
    print("\nLoading feature dataset...")

    df = spark.read.parquet(str(input_path))

    # 2. Назначение выборок
    print("\nAssigning datasets...")

    split_df = assign_split(df)

    # 3. Проверка нераспределённых записей
    print("\nChecking unassigned records...")

    unassigned_count = (
        split_df
        .filter(F.col("split") == "unassigned")
        .count()
    )

    if unassigned_count > 0:
        raise ValueError(
            f"Found {unassigned_count} records without a split!"
        )

    # 4. Статистика по выборкам
    print("\n========== SPLIT STATISTICS ==========")

    statistics = (
        split_df
        .groupBy("split")
        .agg(
            F.count("*").alias("total_records"),
            F.sum("label").alias("positive_records"),
            F.sum(
                F.when(F.col("label") == 0, 1).otherwise(0)
            ).alias("negative_records")
        )
        .orderBy("split")
    )

    statistics.show(truncate=False)

    # 5. Проверка сохранности положительных объектов
    original_positive = (
        df.filter(F.col("label") == 1).count()
    )

    split_positive = (
        split_df
        .groupBy("split")
        .agg(F.sum("label").alias("positive_records"))
        .agg(F.sum("positive_records").alias("total"))
        .first()["total"]
    )

    if original_positive != split_positive:
        raise ValueError(
            "Positive records were lost during splitting!"
        )

    print(f"\nOriginal positive records: {original_positive}")
    print(f"Split positive records: {int(split_positive)}")

    # 6. Сохранение в Parquet с Snappy
    print("\nSaving split datasets...")

    (
        split_df
        .write
        .mode("overwrite")
        .option("compression", "snappy")
        .partitionBy("split")
        .parquet(str(output_path))
    )

    print(f"\nOutput path: {output_path}")

    print("\nDataset splitting completed.")

    return statistics


def main():
    
    spark = None

    try:
        spark = create_spark_session(
            app_name="DataSplitting"
        )
        run_data_split(spark)
    finally:
        stop_spark_session(spark)


if __name__ == "__main__":
    main()