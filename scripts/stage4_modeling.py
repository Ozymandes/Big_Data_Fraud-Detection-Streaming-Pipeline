import getpass
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import (BinaryClassificationEvaluator,
                                    MulticlassClassificationEvaluator)

USER = getpass.getuser()
BASE = f"/user/{USER}/fake_streaming"

FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount", "hour"]


def main():
    spark = (SparkSession.builder
             .appName("FakeStreamingModel")
             .config("spark.sql.shuffle.partitions", "8")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    df = spark.read.parquet(f"{BASE}/processed/*").cache()
    n = df.count()
    n_fraud = df.filter(F.col("Class") == 1).count()
    print(f"Modeling input: {n:,} rows   Fraud: {n_fraud} "
          f"({100*n_fraud/n:.3f}%)\n")

    
    ratio = float(n - n_fraud) / float(n_fraud)
    df = df.withColumn("weight",
                       F.when(F.col("Class") == 1, F.lit(ratio))
                        .otherwise(F.lit(1.0)))

    train, test = df.randomSplit([0.8, 0.2], seed=42)
    print(f"Train: {train.count():,}   Test: {test.count():,}\n")

    pipeline = Pipeline(stages=[
        VectorAssembler(inputCols=FEATURE_COLS, outputCol="features_raw"),
        StandardScaler(inputCol="features_raw", outputCol="features",
                       withMean=True, withStd=True),
        LogisticRegression(featuresCol="features", labelCol="Class",
                           weightCol="weight", maxIter=50, regParam=0.01),
    ])

    print("Training ...")
    model = pipeline.fit(train)

    preds = model.transform(test).cache()

    
    auc_roc = BinaryClassificationEvaluator(
        labelCol="Class", rawPredictionCol="rawPrediction",
        metricName="areaUnderROC").evaluate(preds)
    auc_pr = BinaryClassificationEvaluator(
        labelCol="Class", rawPredictionCol="rawPrediction",
        metricName="areaUnderPR").evaluate(preds)

    mcm = MulticlassClassificationEvaluator(labelCol="Class",
                                            predictionCol="prediction")
    precision = mcm.setMetricName("weightedPrecision").evaluate(preds)
    recall = mcm.setMetricName("weightedRecall").evaluate(preds)
    f1 = mcm.setMetricName("f1").evaluate(preds)

    print("\n=== Confusion matrix (rows=actual, cols=predicted) ===")
    cm = (preds.groupBy("Class", "prediction").count()
                .orderBy("Class", "prediction"))
    cm.show()

    
    tp = preds.filter((F.col("Class") == 1) & (F.col("prediction") == 1)).count()
    fp = preds.filter((F.col("Class") == 0) & (F.col("prediction") == 1)).count()
    fn = preds.filter((F.col("Class") == 1) & (F.col("prediction") == 0)).count()
    tn = preds.filter((F.col("Class") == 0) & (F.col("prediction") == 0)).count()
    fraud_precision = tp / (tp + fp) if (tp + fp) else 0.0
    fraud_recall = tp / (tp + fn) if (tp + fn) else 0.0

    metrics = {
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "weighted_precision": precision,
        "weighted_recall": recall,
        "weighted_f1": f1,
        "fraud_class_precision": fraud_precision,
        "fraud_class_recall": fraud_recall,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "test_rows": tp + fp + fn + tn,
    }

    print("\n=== Test metrics ===")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:>22}: {v:.4f}")
        else:
            print(f"  {k:>22}: {v}")

    
    model.write().overwrite().save(f"{BASE}/model/lr_pipeline")
    (spark.createDataFrame([metrics])
          .coalesce(1)
          .write.mode("overwrite").json(f"{BASE}/metrics"))
    print(f"\nSaved model  → {BASE}/model/lr_pipeline")
    print(f"Saved metrics → {BASE}/metrics")

    spark.stop()



if __name__ == "__main__":
    main()
