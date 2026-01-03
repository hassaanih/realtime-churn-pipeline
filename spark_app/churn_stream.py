from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    from_json, col, current_timestamp,
    window, count, avg, to_timestamp
)
from pyspark.sql.types import *
from pyspark.ml import PipelineModel

# ----------------------------------
# Spark session
# ----------------------------------
spark = SparkSession.builder \
    .appName("ChurnStreaming") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# ----------------------------------
# Schema
# ----------------------------------
schema = StructType([
    StructField("customer_id", StringType()),
    StructField("event_time", StringType()),
    StructField("monthly_charges", DoubleType()),
    StructField("tenure_months", IntegerType()),
    StructField("contract_type", StringType()),
    StructField("support_calls_last_30d", IntegerType()),
    StructField("internet_service", StringType()),
    StructField("churned", IntegerType())
])

# ----------------------------------
# Read from Kafka
# ----------------------------------
raw_df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "kafka:9092") \
    .option("subscribe", "customer_events") \
    .option("startingOffsets", "latest") \
    .option("failOnDataLoss", "false") \
    .load()

events = raw_df.select(
    from_json(col("value").cast("string"), schema).alias("data")
).select("data.*")

# Convert event_time to timestamp (required for metrics)
events = events.withColumn(
    "event_time",
    to_timestamp(col("event_time"))
)

# ----------------------------------
# Load trained ML model
# ----------------------------------
model = PipelineModel.load("/opt/models/churn_model")

predictions = model.transform(events)

# ----------------------------------
# REAL-TIME VISUALIZATION (predictions)
# ----------------------------------
checkpoint_base = "/opt/models/checkpoints/churn_stream"

prediction_output = predictions.select(
    "customer_id",
    "prediction",
    "probability",
    "event_time"
)

prediction_query = prediction_output.writeStream \
    .format("console") \
    .outputMode("append") \
    .option("truncate", False) \
    .option("checkpointLocation", f"{checkpoint_base}/predictions") \
    .start()

# ----------------------------------
# METRICS: churn rate per minute
# ----------------------------------
metrics = predictions \
    .withWatermark("event_time", "2 minutes") \
    .groupBy(window(col("event_time"), "1 minute")) \
    .agg(
        count("*").alias("total_customers"),
        avg(col("prediction")).alias("churn_rate")
    )

metrics_query = metrics.writeStream \
    .format("console") \
    .outputMode("complete") \
    .option("truncate", False) \
    .option("checkpointLocation", f"{checkpoint_base}/metrics") \
    .start()

# ----------------------------------
# Keep streaming alive
# ----------------------------------
spark.streams.awaitAnyTermination()
