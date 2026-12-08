"""
Projekat 3 - Priprema podataka za masinsko ucenje.

Ocisceni skup iz Projekta 1 (HDFS)
  -> izbor osobina (bez identifikatora i kolona koje "odaju" odgovor)
  -> popuna praznih vrednosti -> uklanjanje duplikata
  -> podela: 70 % za treniranje/validaciju, 30 % ostatak za predikciju
  -> Parquet na HDFS + spisak osobina u results/ml_features.json
"""
import argparse
import json
import os
import time

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F

# Numericke kolone koje NE idu u model:
#  - po preporuci autora skupa: vremenski zig, portovi (identifikuju konkretnu vezu)
#  - nase izvedene vremenske kolone (napadi i normalan saobracaj snimani su u razlicito doba dana)
EXCLUDE_NUMERIC = {"icmp_transmit_timestamp", "tcp_srcport", "tcp_dstport", "udp_port",
                   "second", "time_of_day_sec"}

# Kategorijske kolone koje idu u model (autor ih koduje kao dummy promenljive) + nas 'protocol'
CATEGORICAL = ["protocol", "http_request_method", "http_referer", "http_request_version",
               "dns_qry_name_len", "mqtt_conack_flags", "mqtt_protoname", "mqtt_topic"]

# Kolone koje NE idu u model, ali ih cuvamo za filtriranje pri predikciji (vreme, mrezna lokacija)
META = ["frame_time", "hour", "time_of_day_sec", "ip_src_host", "ip_dst_host"]

LABELS = ["Attack_label", "Attack_type"]


def main():
    p = argparse.ArgumentParser(description="Priprema podataka za ML (Projekat 3)")
    p.add_argument("--input", default="hdfs://namenode:9000/data/clean/edgeiiot_parquet")
    p.add_argument("--train-out", default="hdfs://namenode:9000/data/ml/train")
    p.add_argument("--holdout-out", default="hdfs://namenode:9000/data/ml/holdout")
    p.add_argument("--train-fraction", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--features-json", default="/app/results/ml_features.json")
    p.add_argument("--summary-json", default="/app/results/prepare_summary.json")
    a = p.parse_args()

    spark = (SparkSession.builder.appName("P3-Priprema")
             .config("spark.sql.shuffle.partitions", "48")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    t0 = time.time()

    df = spark.read.parquet(a.input)

    # ---------- 1) Numericke osobine: sve double kolone osim izuzetih i konstantnih ----------
    num_all = [c for c, t in df.dtypes if t == "double" and c not in EXCLUDE_NUMERIC]
    maxima = df.select([F.max(F.abs(F.col(c))).alias(c) for c in num_all]).first()
    numeric = [c for c in num_all if maxima[c] not in (None, 0.0)]
    constant = sorted(set(num_all) - set(numeric))
    print(f"Numericke osobine: {len(numeric)}  (izbaceno konstantnih: {constant})")

    # ---------- 2) Izbor kolona i popuna praznih vrednosti ----------
    data = (df.select(META + numeric + CATEGORICAL + LABELS)
              .fillna(0.0, subset=numeric)               # polje ne postoji u paketu -> 0
              .fillna("none", subset=CATEGORICAL))       # isto za tekstualna polja

    # ---------- 3) Uklanjanje duplikata (po osobinama i oznakama) ----------
    n_before = data.count()
    data = data.dropDuplicates(numeric + CATEGORICAL + LABELS)
    data = data.persist(StorageLevel.MEMORY_AND_DISK)    # da bi podela bila deterministicka
    n_after = data.count()
    print(f"Redova pre uklanjanja duplikata: {n_before:,}  posle: {n_after:,}")

    cardinality = data.select([F.countDistinct(c).alias(c) for c in CATEGORICAL]).first().asDict()
    print("Broj razlicitih vrednosti kategorijskih kolona:", cardinality)

    # ---------- 4) Podela na trening (70 %) i ostatak (30 %) ----------
    train, holdout = data.randomSplit([a.train_fraction, 1 - a.train_fraction], seed=a.seed)
    train.write.mode("overwrite").parquet(a.train_out)
    holdout.write.mode("overwrite").parquet(a.holdout_out)

    # ---------- 5) Kontrola: raspodela klasa u oba dela ----------
    tr = {r["Attack_type"]: r["count"] for r in
          spark.read.parquet(a.train_out).groupBy("Attack_type").count().collect()}
    ho = {r["Attack_type"]: r["count"] for r in
          spark.read.parquet(a.holdout_out).groupBy("Attack_type").count().collect()}
    print(f"\n{'Attack_type':22s} {'trening':>10s} {'ostatak':>10s} {'udeo_ostatak':>13s}")
    for k in sorted(tr, key=lambda x: -tr[x]):
        tot = tr[k] + ho.get(k, 0)
        print(f"{k:22s} {tr[k]:>10,} {ho.get(k, 0):>10,} {ho.get(k, 0) / tot:>12.1%}")
    n_tr, n_ho = sum(tr.values()), sum(ho.values())
    print(f"{'UKUPNO':22s} {n_tr:>10,} {n_ho:>10,} {n_ho / (n_tr + n_ho):>12.1%}")

    elapsed = time.time() - t0
    print(f"\nVreme pripreme: {elapsed:.1f} s")

    # ---------- 6) Spisak osobina (koristi ga train.py) i sazetak ----------
    os.makedirs(os.path.dirname(a.features_json), exist_ok=True)
    with open(a.features_json, "w", encoding="utf-8") as f:
        json.dump({"numeric": numeric, "categorical": CATEGORICAL, "meta": META,
                   "labels": LABELS}, f, indent=2)
    with open(a.summary_json, "w", encoding="utf-8") as f:
        json.dump({"rows_before_dedup": n_before, "rows_after_dedup": n_after,
                   "numeric_features": len(numeric), "categorical_features": len(CATEGORICAL),
                   "constant_dropped": constant, "excluded_numeric": sorted(EXCLUDE_NUMERIC),
                   "categorical_cardinality": cardinality,
                   "train_counts": tr, "holdout_counts": ho, "seconds": round(elapsed, 2)},
                  f, indent=2)
    print(f"Osobine: {a.features_json}\nSazetak: {a.summary_json}")
    spark.stop()


if __name__ == "__main__":
    main()