# Slika ML aplikacije Projekta 3: Spark + NumPy + nas kod
FROM spark:3.5.8-java17-python3

# pyspark.ml zahteva NumPy, koji osnovna slika nema
USER root
RUN pip3 install --no-cache-dir numpy==1.26.4 pandas==2.0.3
USER spark

COPY src/ /app/src/
COPY conf/spark-defaults.conf /opt/spark/conf/spark-defaults.conf
WORKDIR /app

# Prvi argument je ime skripte iz src/, ostali argumenti se prosledjuju skripti:
#   docker compose run --rm ml train.py --model rf
# Dodatna Spark podesavanja (npr. za merenje performansi) idu kroz promenljivu SPARK_EXTRA:
#   docker compose run --rm -e "SPARK_EXTRA=--conf spark.cores.max=2" ml train.py ...
ENTRYPOINT ["/bin/bash", "-c", "exec /opt/spark/bin/spark-submit --conf spark.driver.host=$(hostname -i) $SPARK_EXTRA /app/src/\"$0\" \"$@\""]