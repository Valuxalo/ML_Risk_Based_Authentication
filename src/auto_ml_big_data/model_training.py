from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.feature import (
    Imputer,
    OneHotEncoder,
    StringIndexer,
    VectorAssembler,
)
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from config import (SPLITS_PATH, 
                    MODEL_PATH,
                    ENVIRONMENT,
                    SUPPORTED_MODELS,
                    MODEL_NAME
                    )
from spark_session import stop_spark_session, create_spark_session


NUMERIC_FEATURES = [
    "login_hour",
    "login_day_of_week",
    "login_month",
    "login_year",
    "rtt",
    "rtt_missing",
]

CATEGORICAL_FEATURES = [
    "country",
    "region",
    "asn",
    "browser",
    "os",
    "device_type",
]

LABEL_COL = "label"
WEIGHT_COL = "class_weight"



def load_sample(spark):
    df = spark.read.parquet(str(SPLITS_PATH))
    if ENVIRONMENT == 'local':
        train_df = (
            df.filter(F.col("split") == "train")
            .filter(
                (F.col("label") == 1) |
                (
                    (F.col("label") == 0) &
                    (F.rand(seed=42) < 0.01)
                )
            )
        )

    elif ENVIRONMENT == 'cloud':
        train_df = df.filter(F.col("split") == "train")

    return train_df


def calculate_class_weights(train_df: DataFrame):
    """Рассчитывает сбалансированные веса классов."""

    counts = (
        train_df.groupBy(LABEL_COL)
        .count()
        .collect()
    )

    class_counts = {
        int(row[LABEL_COL]): row["count"]
        for row in counts
    }

    negative_count = class_counts.get(0, 0)
    positive_count = class_counts.get(1, 0)

    if positive_count == 0 or negative_count == 0:
        raise ValueError("В обучающей выборке отсутствует один из классов.")

    total_count = negative_count + positive_count

    negative_weight = total_count / (2 * negative_count)
    positive_weight = total_count / (2 * positive_count)

    print("\n========== CLASS DISTRIBUTION ==========")
    print(f"Negative: {negative_count:,}")
    print(f"Positive: {positive_count:,}")
    print(f"Negative weight: {negative_weight:.8f}")
    print(f"Positive weight: {positive_weight:.8f}")

    return negative_weight, positive_weight


def add_class_weights(
    train_df: DataFrame,
    negative_weight: float,
    positive_weight: float,
):
    """Добавляет веса классов в обучающую выборку."""

    return train_df.withColumn(
        WEIGHT_COL,
        F.when(
            F.col(LABEL_COL) == 1,
            F.lit(positive_weight),
        ).otherwise(F.lit(negative_weight)),
    )

# =========================
# MODEL PATH
# =========================

def get_model_path(model_name: str) -> str:
    """Возвращает отдельный путь для сохранения каждой модели."""

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Неизвестная модель: {model_name}. "
            f"Доступные модели: {SUPPORTED_MODELS}"
        )

    if model_name == "logistic_regression":
        return str(MODEL_PATH)

    # MODEL_PATH сейчас указывает на:
    # .../models/logistic_regression/model
    suffix = "/logistic_regression/model"

    model_path = str(MODEL_PATH)

    if not model_path.endswith(suffix):
        raise ValueError(
            "Не удалось определить базовую директорию моделей. "
            "Проверь MODEL_PATH в config.py."
        )

    base_path = model_path[:-len(suffix)]

    return f"{base_path}/random_forest/model"

# =========================
# PIPELINE
# =========================

def build_pipeline(model_name: str) -> Pipeline:
    """Создаёт ML Pipeline для выбранной модели."""

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Неизвестная модель: {model_name}")

    # Заполняем пропуски в RTT медианой.
    imputer = Imputer(
        inputCols=["rtt"],
        outputCols=["rtt_imputed"],
        strategy="median",
    )

    # Кодируем категориальные признаки.
    indexers = [
        StringIndexer(
            inputCol=column,
            outputCol=f"{column}_index",
            handleInvalid="keep",
        )
        for column in CATEGORICAL_FEATURES
    ]

    encoder = OneHotEncoder(
        inputCols=[f"{column}_index" for column in CATEGORICAL_FEATURES],
        outputCols=[f"{column}_encoded" for column in CATEGORICAL_FEATURES],
        handleInvalid="keep",
    )

    # Объединяем числовые и категориальные признаки.
    assembler = VectorAssembler(
        inputCols=[
            "login_hour",
            "login_day_of_week",
            "login_month",
            "login_year",
            "rtt_imputed",
            "rtt_missing",
        ] + [
            f"{column}_encoded"
            for column in CATEGORICAL_FEATURES
        ],
        outputCol="features",
        handleInvalid="keep",
    )

     # Выбор модели
    if model_name == "logistic_regression":

        classifier = LogisticRegression(
            featuresCol="features",
            labelCol=LABEL_COL,
            weightCol=WEIGHT_COL,
            maxIter=50,
            regParam=0.1,
            elasticNetParam=0.0,
            standardization=True,
        )

    elif model_name == "random_forest":

        classifier = RandomForestClassifier(
            featuresCol="features",
            labelCol=LABEL_COL,
            weightCol=WEIGHT_COL,
            numTrees=50,
            maxDepth=8,
            maxBins=32,
            featureSubsetStrategy="sqrt",
            subsamplingRate=0.8,
            seed=42,
        )

    return Pipeline(
        stages=[
            imputer,
            *indexers,
            encoder,
            assembler,
            classifier,
        ]
    )


def run_training(
    spark: SparkSession,
    model_name: str = "logistic_regression",
    train_df: DataFrame | None = None,
):
    """Обучает и сохраняет выбранную модель."""

    print(f"\n========== TRAINING: {model_name.upper()} ==========")

    if train_df is None:
        train_df = load_sample(spark)

    # Веса классов
    negative_weight, positive_weight = calculate_class_weights(
        train_df
    )

    weighted_train = add_class_weights(
        train_df,
        negative_weight,
        positive_weight,
    )

    # Создание Pipeline
    pipeline = build_pipeline(model_name)

    # Обучение
    print("\nStarting model training...")

    model = pipeline.fit(weighted_train)

    # Сохранение
    model_path = get_model_path(model_name)

    model.write().overwrite().save(model_path)

    print("\n========== TRAINING COMPLETED ==========")
    print(f"Model: {model_name}")
    print(f"Saved to: {model_path}")

    return model




if __name__ == "__main__":

    spark = None

    try:
        spark = create_spark_session(
            app_name="ATOModelTraining"
        )

        run_training(
            spark=spark,
            model_name=MODEL_NAME,
        )

    finally:
        stop_spark_session(spark)