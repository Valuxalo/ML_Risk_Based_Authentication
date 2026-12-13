import time
from pathlib import Path
from pyspark import StorageLevel
from pyspark.sql import functions as F
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import (
    StructType,
    StructField,
    IntegerType,
    LongType,
    DoubleType,
    StringType,
    BooleanType,
    TimestampType,
)
from auto_ml_big_data.spark_session import create_spark_session, stop_spark_session
from auto_ml_big_data.config import (
    RAW_DATA_PATH,
    PARQUET_PATH,
)


# ============================================================
# DATA SCHEMA
# ============================================================

SCHEMA = StructType([
    StructField("index", IntegerType(), True),
    StructField("Login Timestamp", TimestampType(), True),
    StructField("User ID", LongType(), True),
    StructField("Round-Trip Time [ms]", DoubleType(), True),
    StructField("IP Address", StringType(), True),
    StructField("Country", StringType(), True),
    StructField("Region", StringType(), True),
    StructField("City", StringType(), True),
    StructField("ASN", IntegerType(), True),
    StructField("User Agent String", StringType(), True),
    StructField("Browser Name and Version", StringType(), True),
    StructField("OS Name and Version", StringType(), True),
    StructField("Device Type", StringType(), True),
    StructField("Login Successful", BooleanType(), True),
    StructField("Is Attack IP", BooleanType(), True),
    StructField("Is Account Takeover", BooleanType(), True),
])

# ============================================================
# HADOOP FILESYSTEM HELPERS
# ============================================================

def get_path_size(spark: SparkSession, path: str | Path) -> int:
    """
    Возвращает размер директории или файла в байтах.
    Работает как с локальными путями, так и с S3A.
    """

    hadoop_path = spark._jvm.org.apache.hadoop.fs.Path(str(path))
    filesystem = hadoop_path.getFileSystem(
        spark.sparkContext._jsc.hadoopConfiguration()
    )

    if not filesystem.exists(hadoop_path):
        return 0

    return filesystem.getContentSummary(hadoop_path).getLength()


def count_month_partitions(
    spark: SparkSession,
    path: str | Path,
) -> int:
    """
    Подсчитывает директории month=... в партиционированном Parquet.
    """

    hadoop_path = spark._jvm.org.apache.hadoop.fs.Path(str(path))
    filesystem = hadoop_path.getFileSystem(
        spark.sparkContext._jsc.hadoopConfiguration()
    )

    if not filesystem.exists(hadoop_path):
        return 0

    count = 0
    stack = [hadoop_path]

    while stack:
        current_path = stack.pop()

        for item in filesystem.listStatus(current_path):
            if item.isDirectory():
                name = item.getPath().getName()

                if name.startswith("month="):
                    count += 1
                else:
                    stack.append(item.getPath())

    return count

# ============================================================
# DATA LOADING
# ============================================================

def load_csv(
    spark: SparkSession,
    path: Path = RAW_DATA_PATH,
):
    """
    Загрузка CSV с использованием явной схемы.
    """

    print("\nLoading CSV...")
    print(f"Input path: {path}")

    df = (
        spark.read
        .format("csv")
        .option("header", True)
        .option("timestampFormat", "yyyy-MM-dd HH:mm:ss.SSS")
        .schema(SCHEMA)
        .load(str(path))
    )

    print("CSV loaded successfully.")

    return df


# ============================================================
# DATASET INFORMATION
# ============================================================

def show_dataset_info(df) -> None:

    print("\n========== DATASET INFO ==========")

    print(f"Number of columns: {len(df.columns)}")
    print(f"Columns: {df.columns}")

    df.printSchema()


def count_rows(df) -> int:
    total = df.count()

    print(f"\nTotal rows: {total:,}")

    return total


def show_sample(df, n: int = 5) -> None:
    print("\n========== DATA SAMPLE ==========")
    df.show(n, truncate=False)

# ============================================================
# CSV TO PARQUET AND PARTITIONING
# ============================================================

def convert_csv_to_parquet(
    df: DataFrame,
    output_path: str | Path = PARQUET_PATH,
) -> tuple[float, int]:

    print("\n========== CSV TO PARQUET AND PARTITIONING ==========")
    print(f"Output path: {output_path}")

    start_time = time.perf_counter()

    # Добавляем колонки для партиционирования
    df = (
        df
        .withColumn("year", F.year(F.col("Login Timestamp")))
        .withColumn("month", F.month(F.col("Login Timestamp")))
    )

    print("\nStarting Parquet write...")

    (
        df.write
        .mode("overwrite")
        .partitionBy("year", "month")
        .option("compression", "snappy")
        .parquet(str(output_path))
    )

    print("Parquet write operation completed.")

    elapsed_time = time.perf_counter() - start_time

    # Проверяем наличие каталога в Object Storage
    spark = df.sparkSession

    hadoop_path = spark._jvm.org.apache.hadoop.fs.Path(
        str(output_path)
    )

    filesystem = hadoop_path.getFileSystem(
        spark.sparkContext._jsc.hadoopConfiguration()
    )

    if not filesystem.exists(hadoop_path):
        raise RuntimeError(
            f"Parquet output directory was not created: {output_path}"
        )

    files = filesystem.listFiles(hadoop_path, True)

    file_count = 0

    while files.hasNext():
        file_info = files.next()

        if file_info.getPath().getName().endswith(".parquet"):
            file_count += 1

    print(f"Parquet files created: {file_count}")

    if file_count == 0:
        raise RuntimeError(
            f"No Parquet files found in: {output_path}"
        )

    # Размер результата
    size_bytes = get_path_size(spark, output_path)

    # Читаем созданный Parquet и проверяем партиции
    print("\nValidating written Parquet...")

    parquet_df = spark.read.parquet(str(output_path))

    partition_count = (
        parquet_df
        .select("year", "month")
        .distinct()
        .count()
    )

    print("\n========== CONVERSION RESULTS ==========")
    print(f"Conversion time: {elapsed_time:.2f} seconds")
    print(f"Parquet size: {size_bytes / (1024 ** 3):.3f} GB")
    print(f"Number of partitions: {partition_count}")
    print(f"Number of files: {file_count}")
    print(f"Output directory: {output_path}")

    return elapsed_time, size_bytes

def run_conversion(
    spark: SparkSession,
    input_path: str | Path = RAW_DATA_PATH,
    output_path: str | Path = PARQUET_PATH,
) -> dict:

    df = load_csv(spark, input_path)

    show_dataset_info(df)

    conversion_time, size_bytes = convert_csv_to_parquet(
        df,
        output_path,
    )

    validate_parquet(spark, output_path)

    return {
        "conversion_time": conversion_time,
        "size_bytes": size_bytes,
        "output_path": str(output_path),
    }

# ============================================================
# PARQUET VALIDATION
# ============================================================

def validate_parquet(
    spark: SparkSession,
    path: str | Path = PARQUET_PATH,
) -> DataFrame:

    print("\n========== PARQUET VALIDATION ==========")

    parquet_df = spark.read.parquet(str(path))

    print("Parquet schema:")
    parquet_df.printSchema()

    print("Sample:")
    parquet_df.show(5, truncate=False)

    return parquet_df


# ============================================================
# CACHING EXPERIMENT
# ============================================================

def run_caching_experiment(
    spark: SparkSession,
    input_path: str | Path = PARQUET_PATH,
) -> dict:

    print("\n========== CACHING EXPERIMENT ==========")

    df = (
        spark.read.parquet(str(input_path))
        .select(
            "Country",
            "Device Type",
            "Login Successful",
            "Is Account Takeover",
        )
    )

    def run_queries(data):

        country_result = (
            data.groupBy("Country")
            .agg(
                F.count("*").alias("total"),
                F.sum(
                    F.col("Is Account Takeover").cast("int")
                ).alias("ato_count"),
            )
            .collect()
        )

        device_result = (
            data.groupBy("Device Type")
            .agg(
                F.count("*").alias("total"),
                F.sum(
                    F.col("Is Account Takeover").cast("int")
                ).alias("ato_count"),
            )
            .collect()
        )

        return len(country_result), len(device_result)

    # Без кэширования
    print("\n--- WITHOUT CACHING ---")

    start_time = time.perf_counter()

    result_without_cache = run_queries(df)

    without_cache_time = time.perf_counter() - start_time

    # С кэшированием
    print("\n--- WITH CACHING ---")

    df.persist(StorageLevel.MEMORY_AND_DISK)

    try:
        start_time = time.perf_counter()

        df.count()

        cache_time = time.perf_counter() - start_time

        start_time = time.perf_counter()

        result_with_cache = run_queries(df)

        with_cache_time = time.perf_counter() - start_time

    finally:
        df.unpersist(blocking=True)

    print("\n========== CACHING RESULTS ==========")

    print(f"Without cache: {without_cache_time:.2f} sec")
    print(f"Cache materialization: {cache_time:.2f} sec")
    print(f"With cache: {with_cache_time:.2f} sec")
    print(f"Total with cache: {cache_time + with_cache_time:.2f} sec")

    print(f"Results without cache: {result_without_cache}")
    print(f"Results with cache: {result_with_cache}")

    return {
        "without_cache_time": without_cache_time,
        "cache_materialization_time": cache_time,
        "with_cache_time": with_cache_time,
        "total_with_cache": cache_time + with_cache_time,
    }

# ============================================================
# DAG EXPERIMENT
# ============================================================

def run_dag_experiment(
    spark: SparkSession,
    input_path: str | Path = PARQUET_PATH,
) -> None:

    print("\n========== DAG EXPERIMENT ==========")

    df = spark.read.parquet(str(input_path))

    result = (
        df
        .withColumn("year", F.year("Login Timestamp"))
        .withColumn("month", F.month("Login Timestamp"))
        .filter(F.col("Is Account Takeover") == True)
        .groupBy("year", "month", "Country")
        .agg(F.count("*").alias("ato_count"))
        .orderBy(F.desc("ato_count"))
    )

    print("\n========== PHYSICAL PLAN ==========")

    result.explain(mode="formatted")

    print("\n========== DAG EXECUTION ==========")

    result.show(50, truncate=False)

    print("\nDAG experiment completed.")

# ============================================================
# MAIN
# ============================================================

def main() -> None:

    spark = None

    try:
        spark = create_spark_session(
            app_name="CSVToParquet"
        )

        run_conversion(spark)
        # run_partitioning_experiment(spark)
        # run_caching_experiment(spark)
        # run_dag_experiment(spark)

    finally:
        stop_spark_session(spark)


if __name__ == "__main__":
    main()
