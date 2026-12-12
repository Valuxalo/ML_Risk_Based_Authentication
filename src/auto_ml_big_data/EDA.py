from pathlib import Path
import os

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data" / "rba-dataset.csv"

OUTPUT_DIR = ROOT_DIR / "data" / "processed"

SPARK_TEMP_DIR = Path(
    "/run/media/vvk/StorageValya/spark-work/tmp"
)

SPARK_WAREHOUSE_DIR = Path(
    "/run/media/vvk/StorageValya/spark-work/warehouse"
)


# ============================================================
# SPARK SESSION
# ============================================================

def create_spark_session(
    app_name: str = "AccountRiskAnalysis",
    master: str = "local[2]",
) -> SparkSession:
    """
    Создание новой SparkSession.
    """

    SPARK_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    SPARK_WAREHOUSE_DIR.mkdir(parents=True, exist_ok=True)

    # Директория для временных файлов Spark
    os.environ["SPARK_LOCAL_DIRS"] = str(SPARK_TEMP_DIR)

    spark = (
        SparkSession.builder
        .master(master)
        .appName(app_name)
        .config(
            "spark.sql.warehouse.dir",
            str(SPARK_WAREHOUSE_DIR),
        )
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )

    print(f"Spark version: {spark.version}")
    print(f"Hadoop version: {spark._jvm.org.apache.hadoop.util.VersionInfo.getVersion()}")

    return spark


def stop_spark_session(spark: SparkSession) -> None:
    """
    Остановка SparkSession и SparkContext.
    """

    if spark is not None:
        spark.stop()
        print("\nSpark stopped.")


# ============================================================
# DATA LOADING
# ============================================================

def load_csv(
    spark: SparkSession,
    file_path: Path = DATA_PATH,
    infer_schema: bool = True,
) -> DataFrame:
    """
    Загрузка CSV в Spark DataFrame.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    print("\nLoading CSV...")

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", infer_schema)
        .option("timestampFormat", "yyyy-MM-dd HH:mm:ss.SSS")
        .csv(str(file_path))
    )

    print("CSV loaded successfully.")

    return df


# ============================================================
# BASIC INFORMATION
# ============================================================

def show_dataset_info(df: DataFrame) -> None:
    """
    Вывод основной информации о датасете.
    """

    print("\n========== DATASET INFO ==========")

    print(f"Columns: {len(df.columns)}")

    print("\nColumn names:")
    print(df.columns)

    print("\nSchema:")
    df.printSchema()


def count_rows(df: DataFrame) -> int:
    """
    Подсчёт количества строк.
    """

    count = df.count()

    print(f"\nNumber of rows: {count:,}")

    return count


def show_sample(
    df: DataFrame,
    n: int = 5,
) -> None:
    """
    Вывод нескольких строк.
    """

    df.show(n, truncate=False)


# ============================================================
# DATA QUALITY
# ============================================================

def calculate_null_counts(df: DataFrame) -> DataFrame:
    """
    Подсчёт пропущенных значений по колонкам.
    """

    expressions = [
        F.count(
            F.when(F.col(c).isNull(), 1)
        ).alias(c)
        for c in df.columns
    ]

    result = df.agg(*expressions)

    print("\n========== NULL COUNTS ==========")

    result.show(vertical=True, truncate=False)

    return result


def calculate_approx_unique_counts(
    df: DataFrame,
) -> DataFrame:
    """
    Приблизительное количество уникальных значений.
    """

    expressions = [
        F.approx_count_distinct(F.col(c)).alias(c)
        for c in df.columns
    ]

    result = df.agg(*expressions)

    print("\n========== APPROX UNIQUE COUNTS ==========")

    result.show(vertical=True, truncate=False)

    return result


# ============================================================
# TARGET ANALYSIS
# ============================================================

def show_target_distribution(
    df: DataFrame,
    target: str = "Is Account Takeover",
) -> DataFrame:
    """
    Распределение классов целевой переменной.
    """

    result = (
        df.groupBy(target)
        .count()
        .orderBy(target)
    )

    print("\n========== TARGET DISTRIBUTION ==========")

    result.show()

    return result


def show_login_distribution(
    df: DataFrame,
    column: str = "Login Successful",
) -> DataFrame:
    """
    Распределение успешных и неуспешных авторизаций.
    """

    result = (
        df.groupBy(column)
        .count()
        .orderBy(column)
    )

    print("\n========== LOGIN DISTRIBUTION ==========")

    result.show()

    return result


# ============================================================
# TIMESTAMP ANALYSIS
# ============================================================

def show_timestamp_range(
    df: DataFrame,
    column: str = "Login Timestamp",
) -> DataFrame:
    """
    Минимальная и максимальная даты.
    """

    result = df.select(
        F.min(column).alias("min_timestamp"),
        F.max(column).alias("max_timestamp"),
    )

    print("\n========== TIMESTAMP RANGE ==========")

    result.show(truncate=False)

    return result

def analyze_ato_by_month(spark: SparkSession):
    """
    Анализ распределения ATO-событий по месяцам.
    """

    print("\n========== ATO DISTRIBUTION BY MONTH ==========")

    df = spark.read.parquet(str(OUTPUT_PATH))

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
    
# ============================================================
# DATA SAVING
# ============================================================

def save_parquet(
    df: DataFrame,
    output_path: Path,
    mode: str = "overwrite",
    compression: str = "snappy",
) -> None:
    """
    Сохранение DataFrame в Parquet.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        df.write
        .mode(mode)
        .option("compression", compression)
        .parquet(str(output_path))
    )

    print(f"\nParquet saved: {output_path}")

def analyze_target_features(
    df: DataFrame,
    target: str = "Is Account Takeover",
) -> None:
    """
    Исследование признаков для положительного класса.
    """

    positive_df = df.filter(F.col(target) == True)

    print("\n========== POSITIVE CLASS ==========")

    print("Positive records:", positive_df.count())

    print("\nATO by country:")
    (
        positive_df
        .groupBy("Country")
        .count()
        .orderBy(F.desc("count"))
        .show(15)
    )

    print("\nATO by device:")
    (
        positive_df
        .groupBy("Device Type")
        .count()
        .orderBy(F.desc("count"))
        .show()
    )

    print("\nATO by login success:")
    (
        positive_df
        .groupBy("Login Successful")
        .count()
        .show()
    )

    print("\nATO by attack IP:")
    (
        positive_df
        .groupBy("Is Attack IP")
        .count()
        .show()
    )

def analyze_ato_rates(df, target="Is Account Takeover"):
    """
    Анализирует долю ATO внутри категорий признаков.
    """

    columns = [
        "Country",
        "Device Type",
        "Login Successful",
        "Is Attack IP",
    ]

    total_count = df.count()

    print(f"\nTotal records: {total_count:,}")

    for column in columns:
        print(f"\n========== {column} ==========")

        result = (
            df.groupBy(column)
            .agg(
                F.count("*").alias("total"),
                F.sum(
                    F.when(F.col(target) == True, 1).otherwise(0)
                ).alias("ato_count"),
            )
            .withColumn(
                "ato_rate",
                F.round(
                    F.col("ato_count") / F.col("total") * 100,
                    6,
                ),
            )
            .orderBy(F.desc("ato_rate"))
        )

        result.show(20, truncate=False)

def analyze_temporal_features(df, target="Is Account Takeover"):
    """
    Анализирует распределение ATO по времени.
    """

    time_df = (
        df.withColumn("hour", F.hour("Login Timestamp"))
        .withColumn("day_of_week", F.date_format("Login Timestamp", "EEEE"))
        .withColumn("month", F.month("Login Timestamp"))
    )

    print("\n========== ATO BY HOUR ==========")

    (
        time_df.groupBy("hour")
        .agg(
            F.count("*").alias("total"),
            F.sum(F.col(target).cast("int")).alias("ato_count"),
        )
        .withColumn(
            "ato_rate",
            F.round(F.col("ato_count") / F.col("total") * 100, 6),
        )
        .orderBy("hour")
        .show(24)
    )

    print("\n========== ATO BY DAY OF WEEK ==========")

    (
        time_df.groupBy("day_of_week")
        .agg(
            F.count("*").alias("total"),
            F.sum(F.col(target).cast("int")).alias("ato_count"),
        )
        .withColumn(
            "ato_rate",
            F.round(F.col("ato_count") / F.col("total") * 100, 6),
        )
        .orderBy(F.desc("ato_rate"))
        .show()
    )

    print("\n========== ATO BY MONTH ==========")

    (
        time_df.groupBy("month")
        .agg(
            F.count("*").alias("total"),
            F.sum(F.col(target).cast("int")).alias("ato_count"),
        )
        .withColumn(
            "ato_rate",
            F.round(F.col("ato_count") / F.col("total") * 100, 6),
        )
        .orderBy("month")
        .show(12)
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main() -> None:

    spark = None
    
    try:
        # 1. Создание SparkSession
        spark = create_spark_session()

        # 2. Загрузка данных
        df = load_csv(spark)

        # 3. Основная информация
        show_dataset_info(df)

        # 4. Количество строк
        count_rows(df)

        # 5. Пример данных
        show_sample(df)

        # 6. Пропущенные значения
        calculate_null_counts(df)

        # 7. Уникальные значения
        calculate_approx_unique_counts(df)

        # 8. Распределение целевой переменной
        show_target_distribution(df)

        # 9. Распределение успешных авторизаций
        show_login_distribution(df)

        # 10. Временной диапазон
        show_timestamp_range(df)

        # 11. Анализ зависимости признаков о тцелевой переменной
        analyze_target_features(df)
        analyze_ato_rates(df)

        # 12. Анализ временных зависимостей
        analyze_temporal_features(df)
    finally:
        # Spark остановится даже при возникновении ошибки
        if spark is not None:
            stop_spark_session(spark)



if __name__ == "__main__":
    main()