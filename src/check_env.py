"""Projekat 3 - provera okruzenja: NumPy, Spark, HDFS i probno MLlib treniranje."""
import numpy as np
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("P3-Provera").getOrCreate()
spark.sparkContext.setLogLevel("WARN")
print("numpy", np.__version__, "| Spark", spark.version)

df = spark.read.parquet("hdfs://namenode:9000/data/clean/edgeiiot_parquet")
print("Redova u ociscenom skupu:", df.count())

# 1% uzorka, 4 numericke kolone, prazne vrednosti -> 0
cols = ["tcp_len", "tcp_flags", "icmp_checksum", "mqtt_len"]
small = df.sample(fraction=0.01, seed=42).select(cols + ["Attack_label"]).na.fill(0)
vec = VectorAssembler(inputCols=cols, outputCol="features").transform(small)
print("Uzorak:", vec.count(), "redova")

model = RandomForestClassifier(labelCol="Attack_label", numTrees=5, seed=42).fit(vec)
print("Probni RF istreniran, broj stabala:", model.getNumTrees)
print("Vaznost osobina:", dict(zip(cols, model.featureImportances.toArray().round(3))))
spark.stop()