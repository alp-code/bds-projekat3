# Projekat 3 – Mašinsko učenje nad velikim podacima (Edge-IIoTset, Spark MLlib)

Predmet: Sistemi za obradu i analizu velikih podataka, 2025/26
Autor: Veljko Mitić

Detekcija mrežnih napada u IoT/IIoT saobraćaju modelima **Random Forest (RF)** i
**Gradient-Boosted Trees (GBT)** iz biblioteke **Spark MLlib**. Modeli se treniraju na delu
očišćenog skupa iz Projekta 1, čuvaju na **HDFS**-u, a zatim primenjuju na ostatak podataka
uz različite prostorno-vremenske parametre (vreme u danu, mreža, IP adresa, protokol).
Aplikacije se izvršavaju na Spark klasteru Docker kontejnera iz Projekta 1.

## Podaci i podela

Ulaz: Parquet skup iz Projekta 1 na HDFS-u (`/data/clean/edgeiiot_parquet`,
2.219.201 paket, 68 kolona). Priprema (`src/prepare_ml.py`):

| Korak | Rezultat |
|---|---|
| Uklanjanje duplikata (po osobinama i oznakama) | 2.219.201 → **1.909.708** redova |
| Izbacivanje kolona koje "otkrivaju" napad (IP adrese, portovi, vreme, payload) | sprečava curenje podataka (data leakage) |
| Izbacivanje konstantnih kolona | 4 kolone (`dns_qry_type`, `http_tls_port`, `icmp_unused`, `mqtt_msg_decoded_as`) |
| Podela 70 / 30 (seed 42) | trening **1.336.316**, test (holdout) **573.392** |

Trening skup se pri treniranju deli još 80 / 20 na trening (1.068.602) i validaciju (267.714).
Holdout skup se **ne koristi** pri treniranju – na njemu radi aplikacija za klasifikaciju.

**Osobine (43):** 35 numeričkih (TCP, MQTT, HTTP, DNS, ICMP, ARP polja) + 7 kategorijskih
(`StringIndexer`) + dužina DNS imena (`dns_qry_name_len` ima 11.543 različite vrednosti, pa se
umesto kategorije koristi broj znakova).

## Arhitektura

```
┌──────────────────────── Docker mreža "bds-p1_bigdata" ─────────────────────┐
│  namenode ── datanode                          (HDFS: podaci, modeli,      │
│                                                 predikcije)                │
│  spark-master ── spark-worker-1 ── spark-worker-2  (2 × 3 jezgra, 2,5 GB)  │
│  ml  (bds-p3-ml: spark-submit train.py / predict.py, poseban kontejner)    │
└────────────────────────────────────────────────────────────────────────────┘
```

Klaster se podiže iz `projekat1`; Projekat 3 dodaje samo kontejner `ml`
(Spark 3.5.8 + NumPy + pandas) koji se priključuje na postojeću mrežu.

## Struktura

```
projekat3/
├── docker-compose.yml        # kontejner ml (spoljna mreža klastera iz P1)
├── app/Dockerfile            # slika: Spark + NumPy + pandas
├── conf/spark-defaults.conf  # adresa mastera, memorija, replikacija 1
├── benchmark_ml.ps1          # automatsko merenje performansi
├── src/
│   ├── check_env.py          # provera okruženja (NumPy, HDFS, mini RF)
│   ├── prepare_ml.py         # osobine, deduplikacija, podela 70/30 -> HDFS
│   ├── train.py              # treniranje + validacija RF/GBT, model -> HDFS
│   ├── predict.py            # klasifikacija holdout skupa sa filterima
│   ├── visualize.py          # grafici rezultata (Matplotlib + Seaborn)
│   └── plot_benchmark_ml.py  # grafici performansi
└── results/                  # JSON/CSV rezultati i grafici
```

## Pokretanje

```powershell
# 0) klaster iz Projekta 1 mora da radi
cd ..\projekat1; docker compose up -d; cd ..\projekat3

# 1) slika i provera okruženja
docker compose build ml
docker compose run --rm ml check_env.py

# 2) priprema podataka (osobine + podela 70/30 na HDFS)
docker compose run --rm ml prepare_ml.py

# 3) treniranje (modeli -> hdfs://namenode:9000/models/<zadatak>_<model>)
docker compose run --rm ml train.py --task binary --model rf --num-trees 20 --max-depth 12
docker compose run --rm ml train.py --task binary --model gbt --max-iter 50 --max-depth 6
docker compose run --rm ml train.py --task multiclass --model rf --num-trees 50 --max-depth 12 --class-weight sqrt

# 4) klasifikacija ostatka podataka (holdout)
docker compose run --rm ml predict.py --model binary_rf
docker compose run --rm ml predict.py --model binary_gbt
docker compose run --rm ml predict.py --model multiclass_rf

# 5) vizuelizacija (lokalno)
pip install pandas matplotlib seaborn scipy
python src\visualize.py
```

## Aplikacija 1 – treniranje (`train.py`)

`Pipeline`: SQLTransformer (dužina DNS imena) → StringIndexer × 7 → VectorAssembler →
RandomForestClassifier / GBTClassifier. Model se čuva kao `PipelineModel` na HDFS-u, pa
aplikacija za klasifikaciju dobija i celu pripremu osobina.

- **Binarna klasifikacija** (Normal / Attack): RF i GBT – zahtev projekta.
- **Višeklasna klasifikacija** (15 klasa): RF, dodatno. (GBT u MLlib podržava samo binarnu
  klasifikaciju; višeklasni GBT preko `OneVsRest` traži Python UDF na workerima.)
- Neuravnoteženost klasa: težine `N / (K · n_c)` (binarno) i njihov koren `sqrt` (višeklasno –
  pune težine su previše kažnjavale klasu Normal: recall 0,75 umesto 0,96).
- Argumenti: `--task`, `--model`, `--num-trees`, `--max-iter`, `--max-depth`, `--max-bins`,
  `--class-weight {balanced,sqrt,none}`, `--sample`, `--tune` (TrainValidationSplit).

## Aplikacija 2 – klasifikacija ostatka podataka (`predict.py`)

Učitava model sa HDFS-a i klasifikuje holdout skup, opciono filtriran
prostorno-vremenskim parametrima:

| Parametar | Značenje |
|---|---|
| `--time-from HH:MM --time-to HH:MM` | vremenski prozor u danu (radi i preko ponoći) |
| `--subnet 192.168.0.` | mreža (prefiks izvorne ili odredišne IP adrese) |
| `--src-ip`, `--dst-ip` | konkretan uređaj |
| `--protocol`, `--attack-type` | vrsta saobraćaja |
| `--tag` | oznaka pokretanja (ime izlaznih fajlova) |

```powershell
docker compose run --rm ml predict.py --model multiclass_rf --time-from 11:00 --time-to 16:00 --tag dan
docker compose run --rm ml predict.py --model multiclass_rf --time-from 19:00 --time-to 23:59 --tag vece
docker compose run --rm ml predict.py --model binary_gbt --subnet 192.168.0. --tag mreza_192_168_0
docker compose run --rm ml predict.py --model binary_gbt --src-ip 192.168.0.170 --tag napadac_170
docker compose run --rm ml predict.py --model multiclass_rf --protocol HTTP --tag http
```

**Izlaz:** sve predikcije kao CSV na HDFS-u (`/results/predictions/<model>_<tag>`),
a lokalno u `results/`: `predict_<model>_<tag>.json` (metrike, matrica konfuzije, vreme),
`_agg.csv` (broj predikcija po satu, protokolu i mrežnoj zoni) i `_sample.csv` (uzorak).

## Rezultati

Test skup (holdout, 573.392 paketa):

| Model | Accuracy | F1 (weighted) | AUC-ROC | Macro F1 |
|---|---|---|---|---|
| Binarni RF | 0,9587 | 0,9589 | 0,9930 | 0,9498 |
| **Binarni GBT** | **0,9611** | **0,9613** | **0,9942** | **0,9529** |
| Višeklasni RF | 0,9311 | 0,9182 | – | 0,6886 |

Metrike na validaciji i testu se razlikuju za manje od 0,001 – modeli nisu preučeni.
GBT propušta 8.135 napada (5,0 %), RF 9.416 (5,7 %).

**Prostorno-vremenski parametri:**

| Pokretanje | Paketa | Rezultat |
|---|---|---|
| višeklasni RF, 11:00–16:00 | 81.346 | accuracy 0,884 |
| višeklasni RF, 19:00–23:59 | 312.607 | accuracy 0,928 |
| binarni GBT, mreža 192.168.0.* | 492.462 | accuracy 0,955 |
| binarni GBT, napadač 192.168.0.170 | 48.930 (svi napadi) | prepoznato 91,9 % |
| višeklasni RF, samo HTTP | 19.350 | accuracy 0,993 |

![Tačnost po satu](results/grafici/6_tacnost_po_satu.png)

**Zaključci**
- Binarna detekcija je stabilna u svim satima (accuracy 0,90–1,00) i u svim mrežnim zonama.
- Napadi **spolja** (DDoS sa lažnih adresa) i paketi bez IP sloja (ARP) prepoznaju se gotovo
  savršeno (≈ 1,00); teški su napadi **iz lokalne mreže** (XSS, SQL injection, Uploading,
  Password), koji izgledaju kao običan unutrašnji saobraćaj.
- Pad tačnosti višeklasnog modela u pojedinim satima (0 h, 11 h, 23 h) ne zavisi od vremena,
  već od toga **koji napad je bio aktivan** (Ransomware, DDoS_HTTP, Uploading imaju nizak recall).
- Najslabije klase: Fingerprinting (F1 0; 68 % prepoznato kao DDoS_ICMP), XSS (recall 0,16),
  Ransomware (0,22) – pojedinačni paketi tih napada često su identični normalnim TCP paketima,
  a ceo snimak napada označen je kao napad.

Svi grafici: `results/grafici/` (metrike, matrice konfuzije, F1 po klasi, važnost osobina,
tačnost po satu i po mrežnoj zoni); zbirna tabela: `results/zbirne_metrike.csv`.

## Analiza performansi

Računar: AMD Ryzen 5 7600 (6 fizičkih / 12 logičkih jezgara), 15 GB RAM;
Docker (WSL2) ograničen na 8 logičkih jezgara i 10 GB.
Spark klaster: 1 do 6 executora (1 jezgro, 768 MB po executoru), isti podaci u svakom merenju
(`spark.sql.files.minPartitionNum=6`), po 2 ponavljanja. Mereno je vreme samog posla
(`fit` / klasifikacija); ukupno vreme sa pokretanjem kontejnera je u `results/benchmark_ml_sazetak.csv`.

```powershell
powershell -ExecutionPolicy Bypass -File benchmark_ml.ps1
python src\plot_benchmark_ml.py
```

| Posao | 1 jezgro | 2 jezgra | 4 jezgra | 6 jezgara | Ubrzanje 1→6 |
|---|---|---|---|---|---|
| Treniranje RF (1,07 mil. redova) | 41,8 s | 23,7 s | 20,5 s | **18,8 s** | 2,2× |
| Treniranje GBT | 179,8 s | 67,1 s | 58,5 s | **53,5 s** | 3,4×* |
| Klasifikacija RF (573.392 reda) | 11,9 s | **8,8 s** | 8,9 s | 10,0 s | 1,2× |
| Klasifikacija GBT | 13,5 s | 8,9 s | **8,7 s** | 9,8 s | 1,4× |

\* GBT sa 1 jezgrom (179,8 s) uključuje trošak nedovoljne memorije (768 MB); sa 2 GB isto
treniranje traje 108,2 s, pa je stvarno ubrzanje GBT-a od 1 do 6 jezgara oko 2,0×, slično kao kod RF.

![Vreme po broju jezgara](results/grafici/benchmark_ml_vreme.png)

![Ubrzanje](results/grafici/benchmark_ml_ubrzanje.png)

**Zaključci**
- **Treniranje se isplati distribuirati:** sa 6 jezgara RF je 2,2× brži, a GBT 3,4×* brži nego
  sa jednim. GBT je oko 3× sporiji od RF, jer se 50 stabala gradi jedno za drugim (svako ispravlja
  greške prethodnog), dok RF gradi svih 20 stabala istovremeno.
- **Memorija je jednako važna kao broj jezgara:** GBT sa 1 jezgrom i 768 MB traje 179,8 s, a
  sa 1 jezgrom i 2 GB 108,2 s (kontrolno merenje). Sa malo memorije keš ne staje u RAM, pa se
  prelivao na disk – zato je ubrzanje sa 2 jezgra prividno veće od idealnog (2,68×).
- **Klasifikacija je kratak posao** (oko 9 s): najbrža je sa 2–4 jezgra, a sa 6 je sporija,
  jer trošak koordinacije executora poništava dobitak.
- Model T(p) = a + b/p + c·p (a, b, c ≥ 0) daje optimalan broj jezgara p* ≈ 4,6 za treniranje
  RF i p* ≈ 3 za klasifikaciju.

## Reference

- PDF uputstvo projekta: *Applying Machine Learning to IoT*; C. McDonald, *Getting Started
  with Apache Spark from Inception to Production*, MapR, 2018; *Monitoring real-time Uber data
  using Spark streaming and ML*. Po uzoru na primer Uber podataka, istrenirani model se
  primenjuje na podskupove podataka izdvojene po vremenu i lokaciji (ovde: mreža / IP adresa).
- M. A. Ferrag et al., *Edge-IIoTset: A New Comprehensive Realistic Cyber Security Dataset
  of IoT and IIoT Applications*, IEEE Access, 2022.
- Apache Spark MLlib dokumentacija – Classification and regression (RandomForestClassifier,
  GBTClassifier).