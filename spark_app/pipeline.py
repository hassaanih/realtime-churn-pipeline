"""Shared Spark ML pieces: the model pipeline and the helpers the stream uses."""

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler

from churn_data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_pipeline() -> Pipeline:
    """Index + one-hot encode the categories, scale everything, fit logistic regression.

    One-hot encoding matters: indexing 'dsl/fiber/none' as 0/1/2 would tell the model
    that fiber is "between" dsl and none, which is meaningless.
    """
    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in CATEGORICAL_FEATURES
    ]
    encoder = OneHotEncoder(
        inputCols=[f"{c}_idx" for c in CATEGORICAL_FEATURES],
        outputCols=[f"{c}_vec" for c in CATEGORICAL_FEATURES],
        handleInvalid="keep",
    )
    assembler = VectorAssembler(
        inputCols=NUMERIC_FEATURES + [f"{c}_vec" for c in CATEGORICAL_FEATURES],
        outputCol="raw_features",
    )
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=False, withStd=True)
    lr = LogisticRegression(featuresCol="features", labelCol="churned", maxIter=100)
    return Pipeline(stages=[*indexers, encoder, assembler, scaler, lr])
