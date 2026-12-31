"""Score live customer events from Kafka with the trained model.

Run inside the Spark container (the Kafka connector is downloaded on first use):
  spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 /opt/spark_app/churn_stream.py

Output:
  * Parquet files in $OUTPUT_DIR/predictions  (read by the dashboard)
  * the per-minute churn metrics printed to the console

Environment variables (defaults match the Docker setup):
  KAFKA_BOOTSTRAP  Kafka address           (default kafka:9092)
  MODEL_DIR        where the model lives   (default /opt/models)
  OUTPUT_DIR       where results go        (default /opt/output)
"""

import os

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092")
MODEL_DIR = os.environ.get("MODEL_DIR", "/opt/models")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/opt/output")
TOPIC = "customer_events"

# The producer sends features only. There is no label in the stream.
EVENT_SCHEMA = StructType([
    StructField("customer_id", StringType()),
    StructField("event_time", StringType()),
    StructField("monthly_charges", DoubleType()),
    StructField("tenure_months", IntegerType()),
    StructField("contract_type", StringType()),
    StructField("support_calls_last_30d", IntegerType()),
    StructField("internet_service", StringType()),
])


def parse_events(raw: DataFrame) -> DataFrame:
    """Kafka rows (binary `value`) -> typed event columns."""
    return (
        raw.select(F.from_json(F.col("value").cast("string"), EVENT_SCHEMA).alias("e"))
        .select("e.*")
        .withColumn("event_time", F.to_timestamp("event_time"))
    )


def score_events(events: DataFrame, model: PipelineModel) -> DataFrame:
    """Add the model's churn probability and yes/no prediction to each event."""
    scored = model.transform(events)
    return scored.select(
        "customer_id",
        "event_time",
        "monthly_charges",
        "tenure_months",
        "contract_type",
        "support_calls_last_30d",
        "internet_service",
        vector_to_array("probability")[1].alias("churn_probability"),
        F.col("prediction").cast("int").alias("predicted_churn"),
    )


def minute_metrics(scored: DataFrame) -> DataFrame:
    """Customers scored and average churn risk per 1-minute window."""
    return (
        scored.withWatermark("event_time", "2 minutes")
        .groupBy(F.window("event_time", "1 minute"))
        .agg(
            F.count("*").alias("customers"),
            F.round(F.avg("churn_probability"), 3).alias("avg_churn_risk"),
            F.round(F.avg("predicted_churn"), 3).alias("predicted_churn_rate"),
        )
    )


def main() -> None:
    spark = (SparkSession.builder.appName("ChurnStreaming")
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())  # producer sends UTC times
    spark.sparkContext.setLogLevel("WARN")

    model = PipelineModel.load(os.path.join(MODEL_DIR, "churn_model"))

    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe", TOPIC)
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .load()
    )
    scored = score_events(parse_events(raw), model)
    checkpoints = os.path.join(OUTPUT_DIR, "checkpoints")

    # 1) Every scored event goes to Parquet, which the dashboard reads.
    scored.writeStream.format("parquet") \
        .option("path", os.path.join(OUTPUT_DIR, "predictions")) \
        .option("checkpointLocation", os.path.join(checkpoints, "predictions")) \
        .outputMode("append") \
        .trigger(processingTime="10 seconds") \
        .start()

    # 2) Per-minute metrics on the console.
    minute_metrics(scored).writeStream.format("console") \
        .outputMode("update") \
        .option("truncate", False) \
        .option("checkpointLocation", os.path.join(checkpoints, "metrics")) \
        .trigger(processingTime="10 seconds") \
        .start()

    spark.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()
