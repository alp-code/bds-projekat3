"""
Projekat 3 - Klasifikacija "ostatka" podataka (30 % holdout, nikad koriscen za treniranje)
sacuvanim RF/GBT modelima, uz prostorno-vremenske parametre.

  vremenski parametri : --time-from / --time-to (vreme u danu, HH:MM)
  prostorni parametri : --subnet (mrezna lokacija, npr. 192.168.0.), --src-ip, --dst-ip
  ostalo              : --protocol, --attack-type (stvarna oznaka, za analizu)

Izlaz (results/):
  predict_<model>_<tag>.json        metrike (accuracy, F1, po klasi, matrica konfuzije, AUC)
  predict_<model>_<tag>_agg.csv     broj paketa po (sat, protokol, mrezna zona, stvarno, predvidjeno)
  predict_<model>_<tag>_sample.csv  uzorak pojedinacnih predikcija
  + sve predikcije kao CSV na HDFS-u: /results/predictions/<model>_<tag>

Primer:
  docker compose run --rm ml predict.py --model binary_rf
  docker compose run --rm ml predict.py --model multiclass_rf --time-from 19:00 --time-to 21:00 --tag vece
"""
import argparse
import csv
import json
import os
import time
from datetime import datetime

from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import (BinaryClassificationEvaluator,
                                   MulticlassClassificationEvaluator)
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F


def parse_time(s):
    parts = [float(x) for x in s.split(":")] + [0.0, 0.0]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def apply_filters(df, a):
    opis = []
    if a.time_from or a.time_to:
        t_from = parse_time(a.time_from) if a.time_from else 0.0
        t_to = parse_time(a.time_to) if a.time_to else 86400.0
        t = F.col("time_of_day_sec")
        cond = (t >= t_from) & (t <= t_to) if t_from <= t_to else (t >= t_from) | (t <= t_to)
        df = df.filter(cond)
        opis.append(f"vreme {a.time_from or '00:00'}-{a.time_to or '24:00'}")
    if a.subnet:
        df = df.filter(F.col("ip_src_host").startswith(a.subnet)
                       | F.col("ip_dst_host").startswith(a.subnet))
        opis.append(f"mreza {a.subnet}*")
    if a.src_ip:
        df = df.filter(F.col("ip_src_host") == a.src_ip)
        opis.append(f"ip_src_host = {a.src_ip}")
    if a.dst_ip:
        df = df.filter(F.col("ip_dst_host") == a.dst_ip)
        opis.append(f"ip_dst_host = {a.dst_ip}")
    if a.protocol:
        vals = [v.strip().upper() for v in a.protocol.split(",")]
        df = df.filter(F.col("protocol").isin(vals))
        opis.append(f"protocol u {vals}")
    if a.attack_type:
        vals = [v.strip() for v in a.attack_type.split(",")]
        df = df.filter(F.col("Attack_type").isin(vals))
        opis.append(f"Attack_type u {vals}")
    return df, opis


def main():
    p = argparse.ArgumentParser(description="Predikcija nad holdout skupom (Projekat 3)")
    p.add_argument("--model", required=True, help="npr. binary_rf, binary_gbt, multiclass_rf")
    p.add_argument("--input", default="hdfs://namenode:9000/data/ml/holdout")
    p.add_argument("--model-dir", default="hdfs://namenode:9000/models")
    p.add_argument("--hdfs-out", default="hdfs://namenode:9000/results/predictions")
    p.add_argument("--results-dir", default="/app/results")
    p.add_argument("--tag", default="sve", help="oznaka ovog pokretanja (u imenu izlaznih fajlova)")
    p.add_argument("--sample-rows", type=int, default=2000)
    p.add_argument("--time-from")
    p.add_argument("--time-to")
    p.add_argument("--subnet", help="prefiks IP adrese, npr. 192.168.0.")
    p.add_argument("--src-ip")
    p.add_argument("--dst-ip")
    p.add_argument("--protocol")
    p.add_argument("--attack-type")
    a = p.parse_args()

    spark = (SparkSession.builder.appName(f"P3-Predict-{a.model}-{a.tag}")
             .config("spark.sql.shuffle.partitions", "48").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    t0 = time.time()

    # oznake klasa i zadatak zapisani pri treniranju
    with open(f"{a.results_dir}/train_{a.model}.json", encoding="utf-8") as f:
        info = json.load(f)
    labels, task = info["labels"], info["task"]

    df, opis = apply_filters(spark.read.parquet(a.input), a)
    print(f"\nModel: {a.model} | filteri: {'; '.join(opis) if opis else '(nema)'}")

    # stvarna oznaka u istom obliku kao pri treniranju
    if task == "binary":
        df = df.withColumn("label", F.col("Attack_label").cast("double"))
    else:
        to_idx = F.create_map(*[x for i, n in enumerate(labels) for x in (F.lit(n), F.lit(float(i)))])
        df = df.withColumn("label", to_idx[F.col("Attack_type")])
    to_name = F.create_map(*[x for i, n in enumerate(labels) for x in (F.lit(float(i)), F.lit(n))])

    model = PipelineModel.load(f"{a.model_dir}/{a.model}")
    t_pred = time.time()
    pred = (model.transform(df)
            .withColumn("true_label", to_name[F.col("label")])
            .withColumn("pred_label", to_name[F.col("prediction")])
            .withColumn("src_net", F.regexp_extract("ip_src_host", r"^(\d+\.\d+\.\d+)\.", 1))
            .withColumn("net_zone", F.when(F.col("ip_src_host").isNull(), "nepoznata")
                                     .when(F.col("ip_src_host").startswith("192.168."), "lokalna")
                                     .otherwise("spoljna")))
    if task == "binary":
        pred = pred.withColumn("p_attack", vector_to_array("probability")[1])
    pred = pred.cache()
    n = pred.count()
    pred_seconds = time.time() - t_pred
    print(f"Klasifikovano paketa: {n:,}  ({pred_seconds:.1f} s)")
    if n == 0:
        print("Nema podataka za zadate filtere.")
        spark.stop()
        return

    # ---------- metrike na testnom skupu ----------
    ev = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
    metrics = {m: round(ev.evaluate(pred, {ev.metricName: m}), 4)
               for m in ["accuracy", "f1", "weightedPrecision", "weightedRecall"]}
    if task == "binary" and pred.select("label").distinct().count() == 2:
        bev = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction")
        metrics["areaUnderROC"] = round(bev.evaluate(pred, {bev.metricName: "areaUnderROC"}), 4)

    k = len(labels)
    cm = [[0] * k for _ in range(k)]
    for r in pred.groupBy("label", "prediction").count().collect():
        cm[int(r["label"])][int(r["prediction"])] += r["count"]
    per = {}
    for i, name in enumerate(labels):
        tp, sup = cm[i][i], sum(cm[i])
        pp = sum(cm[j][i] for j in range(k))
        prec = tp / pp if pp else 0.0
        rec = tp / sup if sup else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if sup or pp:
            per[name] = {"precision": round(prec, 4), "recall": round(rec, 4),
                         "f1": round(f1, 4), "support": sup}
    present = [v["f1"] for v in per.values() if v["support"] > 0]
    metrics["macroF1"] = round(sum(present) / len(present), 4) if present else 0.0

    print("\nMetrike na testnom (holdout) skupu:")
    for m, v in metrics.items():
        print(f"  {m:18s} {v:.4f}")
    print(f"\n{'klasa':22s} {'precision':>9s} {'recall':>8s} {'f1':>8s} {'podrska':>9s}")
    for lbl, m in per.items():
        print(f"{lbl:22s} {m['precision']:>9.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} "
              f"{m['support']:>9,}")

    # ---------- rezultati ----------
    keep = ["frame_time", "hour", "ip_src_host", "ip_dst_host", "src_net", "net_zone", "protocol",
            "true_label", "pred_label"] + (["p_attack"] if task == "binary" else [])
    out = pred.select(keep)

    # 1) sve predikcije -> CSV na HDFS-u (distribuirano upisivanje)
    hdfs_path = f"{a.hdfs_out}/{a.model}_{a.tag}"
    out.write.mode("overwrite").option("header", True).csv(hdfs_path)

    # 2) agregat po vremenu, protokolu i mreznoj zoni -> lokalni CSV (za vizuelizaciju)
    agg = (out.groupBy("hour", "protocol", "net_zone", "true_label", "pred_label").count()
              .orderBy("hour", "protocol", "net_zone", "true_label", "pred_label").collect())
    os.makedirs(a.results_dir, exist_ok=True)
    base = f"{a.results_dir}/predict_{a.model}_{a.tag}"
    with open(f"{base}_agg.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hour", "protocol", "net_zone", "true_label", "pred_label", "count"])
        w.writerows([["" if v is None else v for v in r] for r in agg])

    # 3) uzorak pojedinacnih predikcija -> lokalni CSV
    sample = out.limit(a.sample_rows).collect()
    with open(f"{base}_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keep)
        w.writerows([["" if v is None else v for v in r] for r in sample])

    total = time.time() - t0
    with open(f"{base}.json", "w", encoding="utf-8") as f:
        json.dump({"model": a.model, "task": task, "tag": a.tag, "filters": opis, "rows": n,
                   "metrics": metrics, "per_class": per, "labels": labels,
                   "confusion_matrix": cm, "predict_seconds": round(pred_seconds, 2),
                   "total_seconds": round(total, 2), "hdfs_predictions": hdfs_path}, f, indent=2)

    log = f"{a.results_dir}/vremena_ml.csv"
    new = not os.path.exists(log)
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["vreme", "faza", "zadatak", "model", "jezgra", "redova", "sekundi"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), "predict", task, a.model,
                    spark.conf.get("spark.cores.max", "sva"), n, f"{pred_seconds:.2f}"])

    print(f"\nPredikcije (HDFS): {hdfs_path}")
    print(f"Rezultati: {base}.json, {base}_agg.csv, {base}_sample.csv")
    print(f"Ukupno vreme: {total:.1f} s")
    spark.stop()


if __name__ == "__main__":
    main()