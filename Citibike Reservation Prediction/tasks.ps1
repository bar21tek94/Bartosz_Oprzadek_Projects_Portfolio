# tasks.ps1: odpowiednik Makefile dla Windows PowerShell (nie wymaga instalacji make).
# Uzycie: .\tasks.ps1 all        .\tasks.ps1 smoke        .\tasks.ps1 help
# Domyslnie uzywa config\config_reproduce.yaml: wyniki trafiaja do reports_reproduction\ i models_reproduction\,
# a oficjalne wyniki w repozytorium (reports\, models\, blokada testu) zostaja nietkniete.
# Praca na oficjalnych katalogach: .\tasks.ps1 data -Config config/config.yaml
param(
    [Parameter(Position = 0)][string]$Task = "help",
    [string]$Config = "config/config_reproduce.yaml",
    [string]$Smoke = "config/config_smoke.yaml"
)
$ErrorActionPreference = "Stop"

function Run {
    param([string[]]$Cmd)
    Write-Host (">> " + ($Cmd -join " ")) -ForegroundColor Cyan
    $rest = @()
    if ($Cmd.Length -gt 1) { $rest = $Cmd[1..($Cmd.Length - 1)] }
    & $Cmd[0] @rest
    if ($LASTEXITCODE -ne 0) { throw ("Polecenie zakonczylo sie bledem (kod " + $LASTEXITCODE + "): " + ($Cmd -join " ")) }
}

function Task-Prepare { Run "python", "-m", "src.reproduce", "prepare", "--config", $Config }
function Task-Data { Run "python", "-m", "src.prepare_data", "--config", $Config; Run "python", "-m", "src.external", "--config", $Config }
function Task-Features { Run "python", "-m", "src.features", "--config", $Config }
function Task-Tune { Run "python", "-m", "src.tune", "--config", $Config }
function Task-Select { Run "python", "-m", "src.select_model", "--config", $Config }
function Task-Train { Run "python", "-m", "src.train", "--config", $Config }
function Task-Evaluate { Run "python", "-m", "src.evaluate", "--config", $Config }
function Task-Monitor { Run "python", "-m", "src.monitoring", "--config", $Config }
function Task-Compare { Run "python", "-m", "src.reproduce", "compare", "--config", $Config }
function Task-Test { Run "python", "-m", "pytest" }
function Task-Analysis {
    foreach ($m in "stacking", "decision", "explain", "uncertainty") { Run "python", "-m", ("src." + $m), "--config", $Config }
}
function Task-Smoke {
    Run "python", "-m", "src.prepare_data", "--config", $Smoke
    Run "python", "-m", "src.external", "--config", $Smoke
    Run "python", "-m", "src.features", "--config", $Smoke
    Run "python", "-m", "src.baselines", "--config", $Smoke
}

switch ($Task) {
    "help" {
        Write-Host "Cele: setup, all, smoke, prepare, data, features, tune, select, train, evaluate, evaluate-official, monitor, compare, analysis, test, api, app, docker, clean, clean-data"
        Write-Host "all = prepare, data, features, select, train, evaluate, monitor, compare, test (odtworzenie wynikow od zera)"
    }
    "setup" { Run "python", "-m", "pip", "install", "-r", "requirements.txt" }
    "all" { Task-Prepare; Task-Data; Task-Features; Task-Select; Task-Train; Task-Evaluate; Task-Monitor; Task-Compare; Task-Test }
    "prepare" { Task-Prepare }
    "data" { Task-Data }
    "features" { Task-Features }
    "tune" { Task-Tune }
    "select" { Task-Select }
    "train" { Task-Train }
    "evaluate" { Task-Evaluate }
    "evaluate-official" { Run "python", "-m", "src.evaluate", "--config", "config/config.yaml" }
    "monitor" { Task-Monitor }
    "compare" { Task-Compare }
    "analysis" { Task-Analysis }
    "test" { Task-Test }
    "smoke" { Task-Smoke }
    "api" { Run "python", "-m", "uvicorn", "api.app:app" }
    "app" { Run "python", "-m", "streamlit", "run", "app/streamlit_app.py" }
    "docker" { Run "docker", "build", "-t", "citibike-api", "." }
    "clean" { Run "python", "scripts/clean.py" }
    "clean-data" { Run "python", "scripts/clean.py", "--data" }
    default { throw ("Nieznany cel: " + $Task + ". Uzyj .\tasks.ps1 help") }
}