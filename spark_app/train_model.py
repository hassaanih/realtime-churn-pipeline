from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml import Pipeline

# Spark session
spark = SparkSession.builder \
    .appName("ChurnModelTraining") \
    .getOrCreate()

# -----------------------------
# Create synthetic training data
# -----------------------------
data = []

import random

for _ in range(5000):
    data.append((
        round(random.uniform(20, 120), 2),      # monthly_charges
        random.randint(1, 60),                   # tenure_months
        random.randint(0, 5),                    # support_calls_last_30d
        random.choice(["month-to-month", "one-year", "two-year"]),
        random.choice(["dsl", "fiber", "none"]),
        random.choice([0, 1])                    # churned
    ))

columns = [
    "monthly_charges",
    "tenure_months",
    "support_calls_last_30d",
    "contract_type",
    "internet_service",
    "churned"
]

df = spark.createDataFrame(data, columns)

# -----------------------------
# Feature Engineering
# -----------------------------
contract_indexer = StringIndexer(
    inputCol="contract_type",
    outputCol="contract_idx",
    handleInvalid="keep"
)

internet_indexer = StringIndexer(
    inputCol="internet_service",
    outputCol="internet_idx",
    handleInvalid="keep"
)

assembler = VectorAssembler(
    inputCols=[
        "monthly_charges",
        "tenure_months",
        "support_calls_last_30d",
        "contract_idx",
        "internet_idx"
    ],
    outputCol="features"
)

# -----------------------------
# Model
# -----------------------------
lr = LogisticRegression(
    featuresCol="features",
    labelCol="churned"
)

pipeline = Pipeline(stages=[
    contract_indexer,
    internet_indexer,
    assembler,
    lr
])

# -----------------------------
# Train & Save
# -----------------------------
model = pipeline.fit(df)

model_path = "/opt/models/churn_model"
model.write().overwrite().save(model_path)

print(f"✅ Model trained and saved to {model_path}")

spark.stop()
