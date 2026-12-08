"""
Projekat 3 - Treniranje i validacija modela (Spark MLlib): Random Forest i Gradient-Boosted Trees.

Zadaci:
  binary      - normalan saobracaj (0) ili napad (1)        -> kolona Attack_label
  multiclass  - koja vrsta napada (15 klasa)                -> kolona Attack_type
                (GBT u MLlib podrzava samo 2 klase, pa se za vise klasa koristi One-vs-Rest)

Tok:  /data/ml/train (70 %) -> 80 % treniranje / 20 % validacija
      -> pipeline (priprema osobina + model) -> metrike na validaciji
      -> model se cuva na HDFS: /models/<zadatak>_<model>

Primer:
  docker compose run --rm ml train.py --task binary --model rf
  docker compose run --rm ml train.py --task binary --model gbt --tune
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

from pyspark.ml import Pipeline
from pyspark.ml.classification import (GBTClassifier, OneVsRest,
                                       RandomForestClassifier)
from pyspark.ml.evaluation import (BinaryClassificationEvaluator,
                                   MulticlassClassificationEvaluator)
from pyspark.ml.feature import SQLTransformer, StringIndexer, VectorAssembler
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.sql import SparkSession, functions as F

# Kolona sa DNS imenima ima previse razlicitih vrednosti (~11.500) da bi bila kategorijska;
# umesto imena koristimo njegovu duzinu u znakovima.
HIGH_CARD = "dns_qry_name_len"
DNS_LEN_SQL = (f"SELECT *, CAST(CASE WHEN {HIGH_CARD} = 'none' THEN 0 "
               f"ELSE length({HIGH_CARD}) END AS DOUBLE) AS dns_name_chars FROM __THIS__")


def build_pipeline(feat, a, label_col):
    categorical = [c for c in feat["categorical"] if c != HIGH_CARD]
    numeric = feat["numeric"] + ["dns_name_chars"]

    stages = [SQLTransformer(statement=DNS_LEN_SQL)]
    # StringIndexer: tekst -> broj kategorije; "keep" = nepoznata vrednost dobija posebnu kategoriju
    stages += [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
               for c in categorical]
    feature_cols = numeric + [f"{c}_idx" for c in categorical]
    stages.append(VectorAssembler(inputCols=feature_cols, outputCol="features"))

    common = dict(featuresCol="features", labelCol="label", weightCol="weight",
                  maxBins=a.max_bins, seed=a.seed)
    if a.model == "rf":
        clf = RandomForestClassifier(numTrees=a.num_trees, maxDepth=a.max_depth,
                                     subsamplingRate=0.8, **common)
    else:
        gbt = GBTClassifier(maxIter=a.max_iter, maxDepth=a.max_depth, stepSize=0.1, **common)
        clf = gbt if a.task == "binary" else OneVsRest(classifier=gbt, featuresCol="features",
                                                       labelCol="label", weightCol="weight")
    stages.append(clf)
    return Pipeline(stages=stages), clf, feature_cols


def param_grid(clf, a):
    """Mala mreza hiperparametara za validaciju (TrainValidationSplit)."""
    g = ParamGridBuilder()
    if a.model == "rf":
        g = g.addGrid(clf.numTrees, [20, 50]).addGrid(clf.maxDepth, [8, 12])
    elif a.task == "binary":
        g = g.addGrid(clf.maxIter, [20, 50]).addGrid(clf.maxDepth, [4, 6])
    else:
        sys.exit("--tune nije podrzan za GBT One-vs-Rest (predugo traje)")
    return g.build()


def add_label_and_weight(df, a, labels):
    """label = broj klase; weight = tezina klase: balanced N/(K*n_c), sqrt = koren, none = 1."""
    if a.task == "binary":
        df = df.withColumn("label", F.col("Attack_label").cast("double"))
    else:
        mapping = F.create_map(*[x for i, name in enumerate(labels)
                                 for x in (F.lit(name), F.lit(float(i)))])
        df = df.withColumn("label", mapping[F.col("Attack_type")])

    if a.class_weight in ("balanced", "sqrt"):
        counts = {r["label"]: r["count"] for r in df.groupBy("label").count().collect()}
        n, k = sum(counts.values()), len(counts)
        power = 1.0 if a.class_weight == "balanced" else 0.5
        wmap = F.create_map(*[x for lbl, cnt in counts.items()
                              for x in (F.lit(lbl), F.lit((n / (k * cnt)) ** power))])
        df = df.withColumn("weight", wmap[F.col("label")])
    else:
        df = df.withColumn("weight", F.lit(1.0))
    return df


def per_class_metrics(pred, labels):
    """Matrica konfuzije i precision / recall / F1 po klasi (racunato u Sparku, groupBy)."""
    cm_rows = pred.groupBy("label", "prediction").count().collect()
    k = len(labels)
    cm = [[0] * k for _ in range(k)]
    for r in cm_rows:
        cm[int(r["label"])][int(r["prediction"])] += r["count"]
    per = {}
    for i, name in enumerate(labels):
        tp = cm[i][i]
        fp = sum(cm[j][i] for j in range(k)) - tp
        fn = sum(cm[i]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[name] = {"precision": round(prec, 4), "recall": round(rec, 4),
                     "f1": round(f1, 4), "support": sum(cm[i])}
    return cm, per


def main():
    p = argparse.ArgumentParser(description="Treniranje RF/GBT modela (Projekat 3)")
    p.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    p.add_argument("--model", choices=["rf", "gbt"], default="rf")
    p.add_argument("--input", default="hdfs://namenode:9000/data/ml/train")
    p.add_argument("--model-dir", default="hdfs://namenode:9000/models")
    p.add_argument("--features-json", default="/app/results/ml_features.json")
    p.add_argument("--results-dir", default="/app/results")
    p.add_argument("--sample", type=float, default=1.0, help="deo trening skupa (za brze probe)")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--num-trees", type=int, default=50, help="RF: broj stabala")
    p.add_argument("--max-iter", type=int, default=50, help="GBT: broj iteracija (stabala)")
    p.add_argument("--max-depth", type=int, default=None, help="dubina stabla (RF: 10, GBT: 5)")
    p.add_argument("--max-bins", type=int, default=128)
    p.add_argument("--class-weight", choices=["balanced", "sqrt", "none"], default="balanced",
                   help="balanced = N/(K*n_c), sqrt = koren od toga (blaze), none = bez tezina")
    p.add_argument("--tune", action="store_true", help="izbor hiperparametara (TrainValidationSplit)")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    if a.max_depth is None:
        a.max_depth = 10 if a.model == "rf" else 5
    name = f"{a.task}_{a.model}"
    spark = (SparkSession.builder.appName(f"P3-Train-{name}")
             .config("spark.sql.shuffle.partitions", "48").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    t0 = time.time()

    with open(a.features_json, encoding="utf-8") as f:
        feat = json.load(f)

    df = spark.read.parquet(a.input)
    if a.sample < 1.0:
        df = df.sample(fraction=a.sample, seed=a.seed)
    labels = (["Normal", "Attack"] if a.task == "binary" else
              sorted(r[0] for r in df.select("Attack_type").distinct().collect()))
    df = add_label_and_weight(df, a, labels)

    train, val = df.randomSplit([1 - a.val_fraction, a.val_fraction], seed=a.seed)
    train = train.cache()
    n_train = train.count()
    print(f"\nZadatak: {a.task} | model: {a.model} | klasa: {len(labels)} | "
          f"trening: {n_train:,} redova | tezine klasa: {a.class_weight}")

    pipeline, clf, feature_cols = build_pipeline(feat, a, "label")
    print(f"Osobina: {len(feature_cols)}")

    # ---------- treniranje (uz opcioni izbor hiperparametara) ----------
    t_fit = time.time()
    best_params = {}
    if a.tune:
        tvs = TrainValidationSplit(estimator=pipeline, estimatorParamMaps=param_grid(clf, a),
                                   evaluator=MulticlassClassificationEvaluator(metricName="f1"),
                                   trainRatio=0.8, seed=a.seed, parallelism=1)
        tvs_model = tvs.fit(train)
        model = tvs_model.bestModel
        for params, score in zip(tvs.getEstimatorParamMaps(), tvs_model.validationMetrics):
            desc = {k.name: v for k, v in params.items()}
            print(f"  {desc}  ->  F1 = {score:.4f}")
        best = max(zip(tvs.getEstimatorParamMaps(), tvs_model.validationMetrics), key=lambda x: x[1])
        best_params = {k.name: v for k, v in best[0].items()}
        print("Najbolji parametri:", best_params)
    else:
        model = pipeline.fit(train)
    fit_seconds = time.time() - t_fit
    print(f"Vreme treniranja: {fit_seconds:.1f} s")

    # ---------- validacija ----------
    pred = model.transform(val).cache()
    ev = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
    metrics = {m: round(ev.evaluate(pred, {ev.metricName: m}), 4)
               for m in ["accuracy", "f1", "weightedPrecision", "weightedRecall"]}
    if a.task == "binary":
        bev = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction")
        metrics["areaUnderROC"] = round(bev.evaluate(pred, {bev.metricName: "areaUnderROC"}), 4)
        metrics["areaUnderPR"] = round(bev.evaluate(pred, {bev.metricName: "areaUnderPR"}), 4)
    cm, per = per_class_metrics(pred, labels)

    print("\nMetrike na validacionom skupu:")
    for k, v in metrics.items():
        print(f"  {k:18s} {v:.4f}")
    print(f"\n{'klasa':22s} {'precision':>9s} {'recall':>8s} {'f1':>8s} {'podrska':>9s}")
    for lbl, m in per.items():
        print(f"{lbl:22s} {m['precision']:>9.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} "
              f"{m['support']:>9,}")

    # ---------- vaznost osobina (samo kad je model jedno stablo-ansambl) ----------
    importances = {}
    last = model.stages[-1]
    if hasattr(last, "featureImportances"):
        imp = last.featureImportances.toArray()
        importances = dict(sorted(((c, round(float(v), 5)) for c, v in zip(feature_cols, imp)),
                                  key=lambda x: -x[1]))
        print("\nNajvaznije osobine:")
        for c, v in list(importances.items())[:10]:
            print(f"  {c:28s} {v:.4f}")

    # ---------- cuvanje modela na HDFS i rezultata lokalno ----------
    path = f"{a.model_dir}/{name}"
    model.write().overwrite().save(path)
    total = time.time() - t0
    print(f"\nModel sacuvan: {path}")
    print(f"Ukupno vreme: {total:.1f} s")

    os.makedirs(a.results_dir, exist_ok=True)
    out = {"task": a.task, "model": a.model, "labels": labels, "train_rows": n_train,
           "params": {"num_trees": a.num_trees, "max_iter": a.max_iter, "max_depth": a.max_depth,
                      "max_bins": a.max_bins, "class_weight": a.class_weight,
                      "sample": a.sample, "tuned": a.tune, **best_params},
           "metrics": metrics, "per_class": per, "confusion_matrix": cm,
           "feature_importances": importances, "fit_seconds": round(fit_seconds, 2),
           "total_seconds": round(total, 2), "model_path": path}
    with open(f"{a.results_dir}/train_{name}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    log = f"{a.results_dir}/vremena_ml.csv"
    new = not os.path.exists(log)
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["vreme", "faza", "zadatak", "model", "jezgra", "redova", "sekundi"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), "train", a.task, a.model,
                    spark.conf.get("spark.cores.max", "sva"), n_train, f"{fit_seconds:.2f}"])
    print(f"Rezultati: {a.results_dir}/train_{name}.json")
    spark.stop()


if __name__ == "__main__":
    main()