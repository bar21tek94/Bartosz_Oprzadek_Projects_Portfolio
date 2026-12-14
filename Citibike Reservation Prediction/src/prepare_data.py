"""Pobranie danych Citi Bike, agregacja do stacja x godzina, siatka z zerami i podział chronologiczny.

Kolejność kroków jest częścią metody (uczciwa walidacja):
  1. pobranie miesięcznych archiwów kodem i zapis sum SHA-256 w manifeście,
  2. agregacja każdego miesiąca osobno: liczba odjazdów per stacja startowa i godzina,
  3. wybór najruchliwszych stacji WYŁĄCZNIE z okresu treningowego,
  4. pełna siatka stacja x godzina z zerami, ale tylko w okresie działania stacji,
  5. PODZIAŁ chronologiczny (train < valid < test) zapisany jako kolumna `split`,
  6. walidacja panelu i raport kontroli danych.

Uruchomienie: `python -m src.prepare_data` (szybki test: `--config config/config_smoke.yaml`).
"""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, parse_args, path_of
from src.utils import (
    ensure_dir,
    get_logger,
    read_json,
    register_file,
    set_seed,
    sha256_file,
    ssl_context,
    utc_now_iso,
    write_json,
)

log = get_logger("prepare_data")

# Nazwy kolumn w nowszych plikach (od 2021) i starszych. Sprawdzamy, która wersja jest w pliku.
COLUMN_ALIASES = {
    "started_at": ["started_at", "starttime"],
    "station_id": ["start_station_id", "start station id"],
    "station_name": ["start_station_name", "start station name"],
    "lat": ["start_lat", "start station latitude"],
    "lng": ["start_lng", "start station longitude"],
}
REQUIRED_KEYS = ("started_at", "station_id")


# --------------------------------------------------------------------------- pobranie
def month_list(cfg: dict) -> list[str]:
    """Lista miesięcy w formacie YYYYMM z zakresu z configu (włącznie)."""
    months = pd.period_range(cfg["data"]["months"]["start"], cfg["data"]["months"]["end"], freq="M")
    return [m.strftime("%Y%m") for m in months]


def download_month(cfg: dict, month: str, accept_changed: bool = False) -> Path:
    """Zwraca ścieżkę do archiwum miesiąca. Pobiera je, jeśli go nie ma, i sprawdza sumę SHA-256."""
    raw_dir = ensure_dir(path_of(cfg, "raw_dir"))
    name = cfg["data"]["file_pattern"].format(month=month)
    path = raw_dir / name
    url = f"{cfg['data']['base_url'].rstrip('/')}/{name}"
    if not path.exists():
        part = path.with_suffix(".part")
        log.info("Pobieram %s", url)
        request = urllib.request.Request(url, headers={"User-Agent": "citibike-demand-forecast/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=300, context=ssl_context()) as response, open(part, "wb") as fh:
                shutil.copyfileobj(response, fh)
        except OSError as exc:
            part.unlink(missing_ok=True)
            raise RuntimeError(
                f"Nie udało się pobrać {url} ({exc}). Sprawdź listę plików na stronie system-data "
                f"albo zapisz plik ręcznie jako {path} i uruchom ponownie."
            ) from exc
        part.replace(path)
    register_file(cfg, path, url, accept_changed=accept_changed)
    return path

# --------------------------------------------------------------------------- agregacja miesiąca
def _resolve_columns(header: list[str]) -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for key, options in COLUMN_ALIASES.items():
        match = next((c for c in options if c in header), None)
        if match is None and key in REQUIRED_KEYS:
            raise ValueError(f"W pliku brak kolumny {options}. Kolumny: {header}")
        found[key] = match
    return found


def aggregate_month(zip_path: Path, chunksize: int = 500_000) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Zlicza odjazdy per (stacja startowa, godzina) w jednym archiwum.

    Zwraca: liczby odjazdów, tabelę stacji (średnia pozycja, nazwa) i słownik jakości danych.
    Archiwum może zawierać kilka plików CSV (miesiące z ponad milionem przejazdów są dzielone).
    """
    count_parts: list[pd.DataFrame] = []
    station_parts: list[pd.DataFrame] = []
    quality = {"rows": 0, "missing_station": 0, "bad_timestamp": 0, "csv_files": 0}

    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(
            n
            for n in zf.namelist()
            if n.lower().endswith(".csv") and "__MACOSX" not in n and not Path(n).name.startswith("._")
        )
        if not names:
            raise ValueError(f"W archiwum {zip_path.name} nie ma plików CSV")
        for name in names:
            quality["csv_files"] += 1
            with zf.open(name) as fh:
                header = pd.read_csv(fh, nrows=0).columns.tolist()
            cols = _resolve_columns(header)
            used = [c for c in cols.values() if c]
            with zf.open(name) as fh:
                reader = pd.read_csv(fh, usecols=used, dtype=dict.fromkeys(used, "string"), chunksize=chunksize)
                for chunk in reader:
                    chunk = chunk.rename(columns={v: k for k, v in cols.items() if v})
                    quality["rows"] += len(chunk)
                    chunk["started_at"] = pd.to_datetime(chunk["started_at"], errors="coerce")
                    bad_time = chunk["started_at"].isna()
                    station = chunk["station_id"].str.strip()
                    missing = station.isna() | (station == "")
                    quality["bad_timestamp"] += int(bad_time.sum())
                    quality["missing_station"] += int(missing.sum())
                    chunk = chunk.loc[~bad_time & ~missing].copy()
                    chunk["station_id"] = station[~bad_time & ~missing].astype(str)
                    chunk["hour"] = chunk["started_at"].dt.floor("h").astype("datetime64[ns]")
                    count_parts.append(
                        chunk.groupby(["station_id", "hour"]).size().rename("departures").reset_index()
                    )
                    station_parts.append(_station_chunk(chunk))

    counts = pd.concat(count_parts, ignore_index=True)
    counts = counts.groupby(["station_id", "hour"], as_index=False)["departures"].sum()
    stations = pd.concat(station_parts, ignore_index=True)
    stations = stations.groupby("station_id", as_index=False).agg(
        station_name=("station_name", "last"),
        lat_sum=("lat_sum", "sum"),
        lng_sum=("lng_sum", "sum"),
        coord_n=("coord_n", "sum"),
        trips=("trips", "sum"),
    )
    return counts, stations, quality


def _station_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """Sumy współrzędnych per stacja w porcji danych (średnią liczymy na końcu)."""
    lat = pd.to_numeric(chunk["lat"], errors="coerce") if "lat" in chunk else pd.Series(np.nan, index=chunk.index)
    lng = pd.to_numeric(chunk["lng"], errors="coerce") if "lng" in chunk else pd.Series(np.nan, index=chunk.index)
    name = chunk["station_name"] if "station_name" in chunk else pd.Series("", index=chunk.index, dtype="string")
    tmp = pd.DataFrame(
        {
            "station_id": chunk["station_id"],
            "station_name": name.astype(str),
            "lat": lat,
            "lng": lng,
            "ok": lat.notna() & lng.notna(),
        }
    )
    tmp["lat"] = tmp["lat"].where(tmp["ok"], 0.0)
    tmp["lng"] = tmp["lng"].where(tmp["ok"], 0.0)
    return tmp.groupby("station_id", as_index=False).agg(
        station_name=("station_name", "last"),
        lat_sum=("lat", "sum"),
        lng_sum=("lng", "sum"),
        coord_n=("ok", "sum"),
        trips=("ok", "size"),
    )


def load_or_aggregate_month(cfg: dict, month: str, accept_changed: bool = False):
    """Agregat miesiąca z cache w data/interim/ (cache ważny, dopóki suma SHA-256 archiwum się nie zmieni)."""
    interim = ensure_dir(path_of(cfg, "interim_dir"))
    zip_path = download_month(cfg, month, accept_changed=accept_changed)
    digest = sha256_file(zip_path)
    q_path = interim / f"{month}_quality.json"
    c_path, s_path = interim / f"{month}_counts.parquet", interim / f"{month}_stations.parquet"
    if q_path.exists() and c_path.exists() and s_path.exists() and read_json(q_path).get("sha256") == digest:
        log.info("%s: używam agregatu z cache", month)
        return pd.read_parquet(c_path), pd.read_parquet(s_path), read_json(q_path)
    log.info("%s: agreguję %s (%.0f MB)", month, zip_path.name, zip_path.stat().st_size / 1e6)
    counts, stations, quality = aggregate_month(zip_path, chunksize=int(cfg["data"]["chunksize"]))
    quality.update({"month": month, "sha256": digest, "station_hours": int(len(counts))})
    counts.to_parquet(c_path, index=False)
    stations.to_parquet(s_path, index=False)
    write_json(q_path, quality)
    return counts, stations, quality


# --------------------------------------------------------------------------- stacje, siatka, podział
def split_bounds(cfg: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Granice podziału jako pierwsze godziny następnego zbioru (cała doba należy do jednego zbioru)."""
    split = cfg["data"]["split"]
    train_stop = pd.Timestamp(split["train_end"]) + pd.Timedelta(days=1)
    valid_stop = pd.Timestamp(split["valid_end"]) + pd.Timedelta(days=1)
    if not train_stop < valid_stop:
        raise ValueError("train_end musi być wcześniejszy niż valid_end")
    return train_stop, valid_stop


def select_stations(counts: pd.DataFrame, cfg: dict) -> list[str]:
    """Wybiera najruchliwsze stacje, patrząc TYLKO na okres treningowy (żeby wybór nie znał testu)."""
    train_stop, _ = split_bounds(cfg)
    rules = cfg["data"]["stations"]
    train = counts[counts["hour"] < train_stop]
    total = train.groupby("station_id")["departures"].sum()
    first_hour = train.groupby("station_id")["hour"].min()
    long_enough = first_hour <= (train_stop - pd.Timedelta(days=int(rules["min_history_days"])))
    eligible = total[long_enough.reindex(total.index, fill_value=False)]
    ranked = eligible.sort_index().sort_values(ascending=False, kind="stable")
    chosen = ranked.head(int(rules["top_n"])).index.tolist()
    if not chosen:
        raise ValueError("Żadna stacja nie spełnia warunków wyboru (min_history_days, okres treningowy)")
    return sorted(chosen)


def data_range(cfg: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Pierwsza i ostatnia godzina zakresu danych (od początku pierwszego do końca ostatniego miesiąca)."""
    months = month_list(cfg)
    start = pd.Period(months[0], freq="M").start_time
    end = pd.Period(months[-1], freq="M").end_time.floor("h")
    return start, end


def build_grid(
    counts: pd.DataFrame,
    stations: list[str],
    data_start: pd.Timestamp,
    data_end: pd.Timestamp,
    edge_days: int = 7,
) -> pd.DataFrame:
    """Pełna siatka stacja x godzina, zera tam, gdzie nic nie wypożyczono.

    Okno stacji to zakres od jej pierwszego do ostatniego przejazdu, żeby nie tworzyć fałszywych zer
    sprzed otwarcia albo po zamknięciu. Wyjątek: jeśli pierwszy przejazd leży w ciągu `edge_days` od
    początku danych (albo ostatni w ciągu `edge_days` od końca), stacja działała na brzegu zakresu,
    więc okno sięga do granicy danych. Inaczej godziny bez ruchu na brzegu byłyby ucinane.
    """
    sel = counts[counts["station_id"].isin(stations)]
    bounds = sel.groupby("station_id")["hour"].agg(["min", "max"])
    edge = pd.Timedelta(days=edge_days)
    frames = []
    for sid, row in bounds.iterrows():
        first = data_start if row["min"] - data_start <= edge else row["min"]
        last = data_end if data_end - row["max"] <= edge else row["max"]
        frames.append(pd.DataFrame({"station_id": sid, "hour": pd.date_range(first, last, freq="h")}))
    grid = pd.concat(frames, ignore_index=True)
    grid["hour"] = grid["hour"].astype("datetime64[ns]")
    grid = grid.merge(sel, on=["station_id", "hour"], how="left")
    grid["departures"] = grid["departures"].fillna(0).astype("int32")
    return grid.sort_values(["station_id", "hour"], kind="stable").reset_index(drop=True)


def drop_dst_hours(grid: pd.DataFrame, timezone: str) -> tuple[pd.DataFrame, int]:
    """Usuwa godziny, które w czasie lokalnym nie istnieją (wiosna) albo powtarzają się (jesień).

    Pliki mają czas lokalny bez strefy, więc 2:00-3:00 w dniu zmiany na czas letni to fałszywe zero,
    a powtórzona godzina jesienią zlewa dwie godziny w jedną. Obie godziny w roku wyrzucamy.
    """
    local = pd.DatetimeIndex(grid["hour"]).tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
    keep = ~np.asarray(local.isna())
    return grid.loc[keep].reset_index(drop=True), int((~keep).sum())


def assign_split(grid: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Dodaje kolumnę `split` (train / valid / test) wyłącznie na podstawie czasu godziny."""
    train_stop, valid_stop = split_bounds(cfg)
    out = grid.copy()
    out["split"] = np.where(out["hour"] < train_stop, "train", np.where(out["hour"] < valid_stop, "valid", "test"))
    return out

# --------------------------------------------------------------------------- walidacja
def validate_panel(panel: pd.DataFrame, cfg: dict) -> dict:
    """Sprawdza panel po zbudowaniu. Błędy przerywają przebieg, ostrzeżenia trafiają do raportu."""
    errors: list[str] = []
    warnings: list[str] = []
    if len(panel) < int(cfg["data"]["min_rows"]):
        errors.append(f"Za mało wierszy: {len(panel)} < {cfg['data']['min_rows']}")
    if panel.duplicated(["station_id", "hour"]).any():
        errors.append("Duplikaty pary (stacja, godzina)")
    if (panel["departures"] < 0).any():
        errors.append("Ujemna liczba odjazdów")
    steps = panel.sort_values(["station_id", "hour"]).groupby("station_id")["hour"].diff().dropna()
    if (steps > pd.Timedelta(hours=2)).any():
        errors.append("W siatce są luki dłuższe niż 2 godziny (poza zmianami czasu)")
    ranges = panel.groupby("split")["hour"].agg(["min", "max", "size"])
    for name in ("train", "valid", "test"):
        if name not in ranges.index:
            errors.append(f"Pusty zbiór: {name}")
    if not errors:
        if not (ranges.loc["train", "max"] < ranges.loc["valid", "min"] <= ranges.loc["valid", "max"]
                < ranges.loc["test", "min"]):
            errors.append("Zbiory nie są ułożone chronologicznie")
    zero_share = float((panel["departures"] == 0).mean())
    if zero_share > 0.8:
        warnings.append(f"Ponad 80% zer ({zero_share:.1%}): rozważ wyższy top_n lub krótszy okres")
    if errors:
        raise ValueError("Walidacja panelu nie przeszła: " + "; ".join(errors))
    return {"zero_share": round(zero_share, 4), "warnings": warnings, "rows": int(len(panel))}


# --------------------------------------------------------------------------- całość
def prepare(cfg: dict, accept_changed: bool = False) -> dict:
    set_seed(cfg["project"]["random_state"])
    months = month_list(cfg)
    log.info("Miesiące: %s ... %s (%d plików)", months[0], months[-1], len(months))

    counts_parts, station_parts, quality = [], [], {}
    for month in months:
        c, s, q = load_or_aggregate_month(cfg, month, accept_changed=accept_changed)
        counts_parts.append(c)
        station_parts.append(s)
        quality[month] = {k: v for k, v in q.items() if k != "sha256"}
    counts = pd.concat(counts_parts, ignore_index=True)
    counts = counts.groupby(["station_id", "hour"], as_index=False)["departures"].sum()

    chosen = select_stations(counts, cfg)
    log.info("Wybrano %d stacji (ranking z okresu treningowego)", len(chosen))
    data_start, data_end = data_range(cfg)
    grid = build_grid(counts, chosen, data_start, data_end, int(cfg["data"]["stations"]["edge_days"]))
    grid, dst_removed = drop_dst_hours(grid, cfg["data"]["timezone"])
    panel = assign_split(grid, cfg)
    check = validate_panel(panel, cfg)

    station_info = pd.concat(station_parts, ignore_index=True)
    station_info = station_info.groupby("station_id", as_index=False).agg(
        station_name=("station_name", "last"),
        lat_sum=("lat_sum", "sum"),
        lng_sum=("lng_sum", "sum"),
        coord_n=("coord_n", "sum"),
        trips=("trips", "sum"),
    )
    station_info["lat"] = station_info["lat_sum"] / station_info["coord_n"].replace(0, np.nan)
    station_info["lng"] = station_info["lng_sum"] / station_info["coord_n"].replace(0, np.nan)
    station_info = station_info[station_info["station_id"].isin(chosen)]
    station_info = station_info[["station_id", "station_name", "lat", "lng", "trips"]].reset_index(drop=True)

    out_dir = ensure_dir(path_of(cfg, "processed_dir"))
    panel.to_parquet(out_dir / "panel.parquet", index=False)
    station_info.to_parquet(out_dir / "stations.parquet", index=False)

    by_split = panel.groupby("split").agg(
        rows=("departures", "size"),
        hour_min=("hour", "min"),
        hour_max=("hour", "max"),
        mean_departures=("departures", "mean"),
        zero_share=("departures", lambda s: float((s == 0).mean())),
    )
    report = {
        "created_utc": utc_now_iso(),
        "months": months,
        "monthly_quality": quality,
        "stations_selected": chosen,
        "dst_hours_removed": dst_removed,
        "panel": check,
        "splits": {
            name: {
                "rows": int(r["rows"]),
                "hour_min": str(r["hour_min"]),
                "hour_max": str(r["hour_max"]),
                "mean_departures": round(float(r["mean_departures"]), 3),
                "zero_share": round(float(r["zero_share"]), 4),
            }
            for name, r in by_split.iterrows()
        },
    }
    write_json(path_of(cfg, "reports_dir") / "data_checks.json", report)
    write_json(out_dir / "split_info.json", report["splits"])
    for name, info in report["splits"].items():
        log.info("%-5s %9d wierszy  %s ... %s", name, info["rows"], info["hour_min"], info["hour_max"])
    return report


def main() -> None:
    args = parse_args(
        "Pobiera dane Citi Bike, agreguje do stacja x godzina, dzieli chronologicznie.",
        extra=[
            (
                ("--accept-changed-files",),
                {"action": "store_true", "help": "Zaakceptuj zmienioną sumę SHA-256 pobranych plików."},
            )
        ],
    )
    prepare(load_config(args.config), accept_changed=args.accept_changed_files)


if __name__ == "__main__":
    main()