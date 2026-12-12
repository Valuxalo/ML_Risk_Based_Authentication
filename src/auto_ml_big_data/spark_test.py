from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "rba-dataset.csv"

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("AccountRiskAnalysis")
    .config("spark.driver.memory", "3g")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(str(DATA_PATH))
)

print("Количество строк:", df.count())
print("Количество колонок:", len(df.columns))

df.printSchema()

df.groupBy("Is Account Takeover") \
    .count() \
    .orderBy("Is Account Takeover") \
    .show()
df.groupBy("Login Successful").count().show()

df.select(
    F.min("Login Timestamp").alias("min_timestamp"),
    F.max("Login Timestamp").alias("max_timestamp")
).show(truncate=False)

null_counts = df.select([
    F.count(
        F.when(F.col(c).isNull(), c)
    ).alias(c)
    for c in df.columns
])

null_counts.show(truncate=False, vertical=True)

spark.stop()