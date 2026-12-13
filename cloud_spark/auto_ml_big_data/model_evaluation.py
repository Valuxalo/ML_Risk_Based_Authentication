import json
from pathlib import Path
from os.path import join
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator,
)
from pyspark.ml.functions import vector_to_array
from pyspark.sql.types import DoubleType
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from auto_ml_big_data.model_training import get_model_path
from auto_ml_big_data.config import (MODEL_PATH,
                    SPLITS_PATH,
                    MODEL_NAME,
                    RESULTS_PATH,
                    ENVIRONMENT
)
from auto_ml_big_data.spark_session import stop_spark_session, create_spark_session

def load_sample(spark):
    """
    Загружает validation и test.

    В local используется выборка:
    все положительные записи и 1% отрицательных.

    В cloud загружаются полные выборки.
    """
        
    df = spark.read.parquet(str(SPLITS_PATH))
    if ENVIRONMENT == 'local':
        val_df = (
            df.filter(F.col("split") == "validation")
            .filter(
                (F.col("label") == 1) |
                (
                    (F.col("label") == 0) &
                    (F.rand(seed=42) < 0.01)
                )
            )
        )

        test_df = (
            df.filter(F.col("split") == "test")
            .filter(
                (F.col("label") == 1) |
                (
                    (F.col("label") == 0) &
                    (F.rand(seed=42) < 0.01)
                )
            )
        )
    elif ENVIRONMENT == 'cloud':
        val_df = df.filter(F.col("split") == "validation")
        test_df = df.filter(F.col("split") == "test")

    return val_df, test_df

def load_model(spark: SparkSession, model_name: str = MODEL_NAME):
    """
    Загружает сохранённую Spark PipelineModel.
    """

    model_path = get_model_path(model_name)

    print(f"Loading model: {model_name}")
    print(f"Model path: {model_path}")

    return PipelineModel.load(str(model_path))

def evaluate_model(
    predictions: DataFrame,
    dataset_name: str,
    threshold: float = 0.5,
    label_col: str = "label",
    prediction_col: str = "prediction",
    probability_col: str = "probability",
) -> dict:
    """
    Рассчитывает метрики бинарной классификации
    для задачи обнаружения Account Takeover.

    Положительный класс: 1 (ATO).
    """

    # Проверяем, что модель действительно сформировала предсказания
    required_columns = {
        label_col,
        probability_col,
    }

    missing_columns = required_columns - set(predictions.columns)

    if missing_columns:
        raise ValueError(
            f"В predictions отсутствуют колонки: {missing_columns}"
        )

    # Пересчитываем prediction с выбранным threshold.
    predictions = predictions.withColumn(
        prediction_col,
        (
            vector_to_array(F.col("probability"))[1] >= F.lit(threshold)
        ).cast("double"),
    )

    # -----------------------------
    # 1. Multiclass metrics
    # -----------------------------

    metrics = {
        "threshold": float(threshold),
    }
    evaluator_metrics = {
        "precision": "precisionByLabel",
        "recall": "recallByLabel",
        "f1": "fMeasureByLabel",
        "accuracy": "accuracy",
    }

    for metric_name, spark_metric in evaluator_metrics.items():

        evaluator = MulticlassClassificationEvaluator(
            labelCol=label_col,
            predictionCol=prediction_col,
            metricName=spark_metric,
            metricLabel=1.0,
        )

        metrics[metric_name] = evaluator.evaluate(predictions)

    # -----------------------------
    # 2. Binary classification metrics
    # -----------------------------

    binary_metrics = {
        "pr_auc": "areaUnderPR",
        "roc_auc": "areaUnderROC",
    }

    for metric_name, spark_metric in binary_metrics.items():

        evaluator = BinaryClassificationEvaluator(
            labelCol=label_col,
            rawPredictionCol="rawPrediction",
            metricName=spark_metric,
        )

        metrics[metric_name] = evaluator.evaluate(predictions)

    # -----------------------------
    # 3. Confusion Matrix
    # -----------------------------

    confusion_matrix = (
        predictions
        .groupBy(label_col, prediction_col)
        .count()
        .collect()
    )

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    for row in confusion_matrix:

        actual = int(row[label_col])
        predicted = int(row[prediction_col])
        count = row["count"]

        if actual == 1 and predicted == 1:
            tp = count

        elif actual == 0 and predicted == 1:
            fp = count

        elif actual == 0 and predicted == 0:
            tn = count

        elif actual == 1 and predicted == 0:
            fn = count

    metrics["tp"] = tp
    metrics["fp"] = fp
    metrics["tn"] = tn
    metrics["fn"] = fn

    # -----------------------------
    # 4. Additional statistics
    # -----------------------------

    metrics["total_records"] = tp + fp + tn + fn
    metrics["actual_positives"] = tp + fn
    metrics["predicted_positives"] = tp + fp

    # -----------------------------
    # 5. Output
    # -----------------------------
    
    print("\n========== MODEL EVALUATION ==========")
    print(f"\n========== {dataset_name} ==========")
    print(f"Threshold: {threshold:.2f}")

    print("\nClassification metrics:")

    for metric in [
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "accuracy",
    ]:
        print(f"{metric:<20}: {metrics[metric]:.6f}")

    print("\nConfusion Matrix:")
    print(f"True Positives (TP):  {tp}")
    print(f"False Positives (FP): {fp}")
    print(f"True Negatives (TN):  {tn}")
    print(f"False Negatives (FN): {fn}")

    print("\nAdditional statistics:")
    print(f"Total records:        {metrics['total_records']}")
    print(f"Actual ATO:           {metrics['actual_positives']}")
    print(f"Predicted ATO:        {metrics['predicted_positives']}")

    return metrics


def save_metrics(
    spark: SparkSession,
    results: dict,
    model_name: str = MODEL_NAME,
):
    """
    Сохраняет метрики локально или в Yandex Object Storage.
    """

    metrics_json = json.dumps(
        results,
        indent=4,
        ensure_ascii=False,
    )

    metrics_path = join(
        str(RESULTS_PATH),
        model_name,
        "metrics",
    )

    if ENVIRONMENT == "local":

        output_path = Path(metrics_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        output_path.write_text(
            metrics_json,
            encoding="utf-8",
        )

    elif ENVIRONMENT == "cloud":

        # Удаляем предыдущую папку с результатами, если она существует.
        hadoop_path = spark._jvm.org.apache.hadoop.fs.Path(metrics_path)
        filesystem = hadoop_path.getFileSystem(
            spark._jsc.hadoopConfiguration()
        )

        if filesystem.exists(hadoop_path):
            filesystem.delete(hadoop_path, True)

        # Spark сохраняет JSON в виде одного текстового файла
        # внутри выходной директории.
        spark.sparkContext.parallelize(
            [metrics_json],
            1,
        ).saveAsTextFile(metrics_path)

    print(f"\nMetrics saved to: {metrics_path}")

def find_best_threshold(
    predictions: DataFrame,
    label_col: str = "label",
    probability_col: str = "probability",
    beta: float = 2.0,
    min_precision: float = 0.0,
) -> dict:
    """
    Подбирает threshold на validation по максимальному F-beta.

    По умолчанию используется F2.
    Можно задать минимальный Precision.
    """

    # Получаем вероятность положительного класса.
    probabilities = predictions.select(
        F.col(label_col).cast("double").alias("label"),
        vector_to_array(F.col(probability_col))[1].alias("probability"),
    )

    # Проверяем количество положительных примеров.
    positive_count = probabilities.filter(
        F.col("label") == 1
    ).count()

    if positive_count == 0:
        raise ValueError(
            "В validation отсутствуют положительные примеры."
        )

    # Получаем распределение предсказаний по порогам.
    # Используем сетку threshold с шагом 0.01.
    thresholds = [
        i / 100
        for i in range(1, 100)
    ]

    threshold_df = predictions.sparkSession.createDataFrame(
        [(float(t),) for t in thresholds],
        ["threshold"],
    )

    # Для каждого порога рассчитываем TP, FP и FN.
    metrics_df = (
        probabilities.crossJoin(threshold_df)
        .groupBy("threshold")
        .agg(
            F.sum(
                F.when(
                    (F.col("probability") >= F.col("threshold"))
                    & (F.col("label") == 1),
                    1,
                ).otherwise(0)
            ).alias("tp"),

            F.sum(
                F.when(
                    (F.col("probability") >= F.col("threshold"))
                    & (F.col("label") == 0),
                    1,
                ).otherwise(0)
            ).alias("fp"),

            F.sum(
                F.when(
                    (F.col("probability") < F.col("threshold"))
                    & (F.col("label") == 1),
                    1,
                ).otherwise(0)
            ).alias("fn"),
        )
        .withColumn(
            "precision",
            F.when(
                F.col("tp") + F.col("fp") > 0,
                F.col("tp") / (F.col("tp") + F.col("fp")),
            ).otherwise(0.0),
        )
        .withColumn(
            "recall",
            F.col("tp") / (F.col("tp") + F.col("fn")),
        )
    )

    beta_squared = beta ** 2

    metrics_df = metrics_df.withColumn(
        "f_beta",
        F.when(
            beta_squared * F.col("precision") + F.col("recall") > 0,
            (
                (1 + beta_squared)
                * F.col("precision")
                * F.col("recall")
            )
            / (
                beta_squared * F.col("precision")
                + F.col("recall")
            ),
        ).otherwise(0.0),
    )

    # Применяем ограничение по Precision.
    best = (
        metrics_df
        .filter(F.col("precision") >= min_precision)
        .orderBy(
            F.desc("f_beta"),
            F.desc("precision"),
            F.desc("threshold"),
        )
        .first()
    )

    if best is None:
        raise ValueError(
            "Не найден threshold, удовлетворяющий min_precision."
        )

    result = {
        "threshold": float(best["threshold"]),
        "f_beta": float(best["f_beta"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "beta": beta,
        "min_precision": min_precision,
    }

    print("\n========== THRESHOLD OPTIMIZATION ==========")
    print(f"Optimization metric: F{beta}")
    print(f"Best threshold:      {result['threshold']:.2f}")
    print(f"F{beta}-score:          {result['f_beta']:.6f}")
    print(f"Precision:           {result['precision']:.6f}")
    print(f"Recall:              {result['recall']:.6f}")

    return result


def run_evaluation(
    spark: SparkSession,
    val_df: DataFrame = None,
    test_df: DataFrame = None,
    model_name: str = MODEL_NAME
):
    """
    Полный процесс оценки сохранённой модели.
    """

    print("\nLoading datasets and model...")

    if val_df is None or test_df is None:
        val_df, test_df = load_sample(spark)

    model = load_model(spark, model_name)

    print("\n========== DATASET SIZES ==========")
    print(f"Validation: {val_df.count():,}")
    print(f"Test:       {test_df.count():,}")

    # -----------------------------
    # 1. Validation evaluation
    # -----------------------------

    val_predictions = model.transform(val_df)

    # Подбираем threshold только на validation.
    threshold_results = find_best_threshold(
        val_predictions,
        beta=2.0,
        min_precision=0.0,
    )

    best_threshold = threshold_results["threshold"]

    val_metrics = evaluate_model(
        val_predictions,
        dataset_name="VALIDATION",
        threshold=best_threshold,
    )

    # -----------------------------
    # 2. Test evaluation
    # -----------------------------

    test_predictions = model.transform(test_df)

    test_metrics = evaluate_model(
        test_predictions,
        dataset_name="TEST",
        threshold=best_threshold,
    )

    # -----------------------------
    # 3. Save results
    # -----------------------------

    results = {
        "model": MODEL_NAME,
        "threshold_optimization": threshold_results,
        "validation": val_metrics,
        "test": test_metrics,
    }

    save_metrics(
        spark,
        results,
        model_name=MODEL_NAME,
    )

    return results

def main():

    spark = create_spark_session(
        app_name="ATOModelEvaluation",
    )

    try:
        run_evaluation(spark)

    finally:
        stop_spark_session(spark)


if __name__ == "__main__":
    main()