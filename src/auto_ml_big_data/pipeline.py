from datetime import datetime
import logging

from auto_ml_big_data.config import ENVIRONMENT, MODEL_NAME
from auto_ml_big_data.spark_session import (
    create_spark_session,
    stop_spark_session,
)
from auto_ml_big_data.upload_data import upload_file
from auto_ml_big_data.convert_to_parquet import run_conversion
from auto_ml_big_data.feature_engineering import run_feature_engineering
from auto_ml_big_data.data_split import run_data_split
from auto_ml_big_data.model_training import run_training
from auto_ml_big_data.model_evaluation import run_evaluation


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)


def run_pipeline():
    """
    Запускает полный ETL и ML pipeline для обнаружения Account Takeover.

    Этапы:
        1. CSV -> Parquet.
        2. Feature Engineering.
        3. Разделение данных.
        4. Обучение модели.
        5. Оценка модели.
    """

    spark = None
    start_time = datetime.now()

    logger.info("=" * 60)
    logger.info("ACCOUNT TAKEOVER DETECTION PIPELINE")
    logger.info("=" * 60)

    logger.info("Environment: %s", ENVIRONMENT)
    logger.info("Model: %s", MODEL_NAME)

    try:
        # -----------------------------
        # 1. Spark session
        # -----------------------------

        logger.info("STEP 1: Creating Spark session")

        spark = create_spark_session(
            app_name="AccountTakeoverDetectionPipeline",
        )

        logger.info("Spark session created successfully")


        # -----------------------------
        # 2. CSV -> Parquet
        # -----------------------------

        logger.info("STEP 2: CSV to Parquet conversion")

        run_conversion(spark)

        logger.info("Parquet conversion completed")

        # -----------------------------
        # 3. Feature Engineering
        # -----------------------------

        logger.info("STEP 3: Feature Engineering")

        run_feature_engineering(spark)

        logger.info("Feature Engineering completed")

        # -----------------------------
        # 4. Data Splitting
        # -----------------------------

        logger.info("STEP 4: Data Splitting")

        run_data_split(spark)

        logger.info("Data splitting completed")

        # -----------------------------
        # 5. Model Training
        # -----------------------------

        logger.info("STEP 5: Model Training")

        run_training(spark, model_name=MODEL_NAME)

        logger.info("Model training completed")

        # -----------------------------
        # 6. Model Evaluation
        # -----------------------------

        logger.info("STEP 6: Model Evaluation")

        run_evaluation(spark, model_name=MODEL_NAME)

        logger.info("Model evaluation completed")

        # -----------------------------
        # 7. Pipeline summary
        # -----------------------------

        elapsed_time = datetime.now() - start_time

        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("Model: %s", MODEL_NAME)
        logger.info("Environment: %s", ENVIRONMENT)
        logger.info("Execution time: %s", elapsed_time)
        logger.info("=" * 60)

    except Exception:
        logger.exception("Pipeline execution failed")
        raise

    finally:
        if spark is not None:
            logger.info("Stopping Spark session")
            stop_spark_session(spark)

        logger.info("Pipeline execution finished")


def main():
    run_pipeline()


if __name__ == "__main__":
    main()