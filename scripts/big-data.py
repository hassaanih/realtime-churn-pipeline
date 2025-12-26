from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col
from pyspark.sql.types import StructType, StructField, StringType, DoubleType
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegressionModel

# Create Spark session
spark = SparkSession.builder \
    .appName("StreamingChurnPrediction") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# Read from Kafka container (use container name on Docker network)
stream_df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "kafka:9092") \
    .option("subscribe", "customer-events") \
    .load()

# Define schema for incoming JSON
schema = StructType([
    StructField("customer_id", StringType()),
    StructField("tenure", DoubleType()),
    StructField("monthly_charges", DoubleType()),
    StructField("total_charges", DoubleType())
])

# Parse JSON values
parsed_df = stream_df.select(
    from_json(col("value").cast("string"), schema).alias("data")
).select("data.*")

# Feature assembler
assembler = VectorAssembler(
    inputCols=["tenure", "monthly_charges", "total_charges"],
    outputCol="features"
)

feature_stream = assembler.transform(parsed_df)

# Load trained Logistic Regression model
model = LogisticRegressionModel.load("models/churn_lr_model")

# Make predictions
predictions = model.transform(feature_stream)

# Select output columns
output = predictions.select(
    "customer_id",
    "probability",
    "prediction"
)

# Write stream to console
query = output.writeStream \
    .outputMode("append") \
    .format("console") \
    .start()

query.awaitTermination()
