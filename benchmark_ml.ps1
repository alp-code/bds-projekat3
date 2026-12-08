# benchmark_ml.ps1 - merenje performansi Projekta 3 (treniranje i klasifikacija)
# Klaster iz projekat1 mora da radi. Pokretanje iz foldera projekat3:
#   powershell -ExecutionPolicy Bypass -File benchmark_ml.ps1
param(
    [int]   $Repeat = 2,
    [int[]] $Cores  = @(1, 2, 4, 6)
)

$benchDir = "results\bench"
New-Item -ItemType Directory -Force -Path $benchDir | Out-Null
$out = "results\benchmark_ml.csv"                       # ukupno vreme svakog pokretanja
$inv = [Globalization.CultureInfo]::InvariantCulture    # decimalna TACKA, ne zarez
if (-not (Test-Path $out)) {
    Set-Content -Path $out -Value "aplikacija,model,jezgra,ponavljanje,sekundi" -Encoding ascii
}

function Record($app, $model, $cores, $rep, $sec) {
    $line = "{0},{1},{2},{3},{4}" -f $app, $model, $cores, $rep, $sec.ToString("F2", $inv)
    Add-Content -Path $out -Value $line -Encoding ascii
    Write-Host ("  {0,-8} {1,-4} jezgra={2}  pon={3}  {4,7:F2} s" -f $app, $model, $cores, $rep, $sec)
}

# ---------------- poslovi (isti parametri kao finalni modeli) ----------------
# Modeli i rezultati idu u ODVOJENE foldere - finalni modeli i rezultati se ne diraju.
$common = @("--model-dir", "hdfs://namenode:9000/models_bench", "--results-dir", "/app/results/bench")
$predOut = @("--tag", "bench", "--hdfs-out", "hdfs://namenode:9000/bench/predictions")

$trainJobs = [ordered]@{
    "rf"  = @("train.py", "--task", "binary", "--model", "rf",
              "--num-trees", "20", "--max-depth", "12") + $common
    "gbt" = @("train.py", "--task", "binary", "--model", "gbt",
              "--max-iter", "50", "--max-depth", "6") + $common
}
$predictJobs = [ordered]@{
    "rf"  = @("predict.py", "--model", "binary_rf")  + $predOut + $common
    "gbt" = @("predict.py", "--model", "binary_gbt") + $predOut + $common
}

# Pokrece jednu ML aplikaciju sa ogranicenim brojem jezgara.
# Izlaz poslednjeg pokretanja svakog posla cuva se u results\bench\izlaz_<posao>.txt
function Run-Ml($c, $jobArgs, $logName) {
    $extra = "--conf spark.cores.max=$c --conf spark.executor.cores=1 --conf spark.executor.memory=768m --conf spark.sql.files.minPartitionNum=6"
    docker compose run --rm -e "SPARK_EXTRA=$extra" ml @jobArgs 2>$null |
        Out-File -Encoding utf8 "$benchDir\izlaz_$logName.txt"
}

# ---------------- zagrevanje (ne belezi se) ----------------
Write-Host "Zagrevanje..."
Run-Ml 6 @("train.py", "--task", "binary", "--model", "rf", "--num-trees", "5", "--sample", "0.1",
           "--model-dir", "hdfs://namenode:9000/models_zagrevanje",
           "--results-dir", "/app/results/zagrevanje") "zagrevanje"

# ---------------- merenje ----------------
$start = Get-Date
foreach ($c in $Cores) {
    Write-Host "=== $c jezgara ==="
    for ($r = 1; $r -le $Repeat; $r++) {
        foreach ($m in $trainJobs.Keys) {          # prvo treniranje (pravi model) ...
            $jobArgs = $trainJobs[$m]
            $t = Measure-Command { Run-Ml $c $jobArgs "train_$m" }
            if ($LASTEXITCODE -ne 0) { Write-Warning "GRESKA: train $m jezgra=$c"; continue }
            Record "train" $m $c $r $t.TotalSeconds
        }
        foreach ($m in $predictJobs.Keys) {        # ... pa klasifikacija tim modelom
            $jobArgs = $predictJobs[$m]
            $t = Measure-Command { Run-Ml $c $jobArgs "predict_$m" }
            if ($LASTEXITCODE -ne 0) { Write-Warning "GRESKA: predict $m jezgra=$c"; continue }
            Record "predict" $m $c $r $t.TotalSeconds
        }
    }
}
Write-Host ("Gotovo za {0:F1} min. Rezultati: $out i $benchDir\vremena_ml.csv" -f ((Get-Date) - $start).TotalMinutes)