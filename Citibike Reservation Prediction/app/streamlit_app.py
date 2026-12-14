"""Demo: prognoza popytu na rowery miejskie (Streamlit).

Uruchomienie: `streamlit run app/streamlit_app.py` (otworzy się w przeglądarce, domyślnie http://localhost:8501).

Dwa tryby danych:
  - SYMULACJA: dane syntetyczne (żadnych danych Citi Bike), można suwakami zmieniać godzinę, pogodę i poziom popytu,
  - LOKALNE DANE: prawdziwe dane z Twojego komputera (zbiory train i valid), jeśli plik data/processed/features.parquet
    istnieje. Dane nie są częścią repozytorium (licencja Citi Bike).
Model liczy prognozę tak samo jak API: przez `src.predict.predict_one`.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config, path_of  # noqa: E402
from src.predict import InvalidRequest, UnknownStation, load_artifacts, predict_one  # noqa: E402
from src.sample_request import build_sample_request  # noqa: E402
from src.simulation import simulate_history, simulate_weather  # noqa: E402
from src.utils import read_json  # noqa: E402

SIM, LOCAL = "Symulacja (dane syntetyczne)", "Lokalne dane (train/valid)"

st.set_page_config(page_title="Prognoza popytu na rowery miejskie", page_icon="🚲", layout="wide")


@st.cache_resource(show_spinner="Ładuję model...")
def get_artifacts():
    cfg = load_config()
    return cfg, load_artifacts(cfg)


cfg, art = get_artifacts()
processed, external, reports = path_of(cfg, "processed_dir"), path_of(cfg, "external_dir"), path_of(cfg, "reports_dir")
local_available = (processed / "features.parquet").exists() and (external / "weather_hourly.parquet").exists()


def stations_frame(values: dict | None = None, selected: str | None = None) -> pd.DataFrame:
    """Tabela do mapy: położenie stacji, rozmiar i kolor (wybrana stacja wyróżniona, opcjonalnie skala prognozy)."""
    df = pd.DataFrame({"station_id": list(art.stations), "lat": [s["lat"] for s in art.stations.values()], "lon": [s["lng"] for s in art.stations.values()]})
    if values:
        v = df["station_id"].map(values).astype(float)
        df["size"] = 40 + 260 * (v / max(v.max(), 1e-9)).fillna(0)
    else:
        df["size"] = 60.0
    df["color"] = np.where(df["station_id"] == selected, "#d62728", "#1f77b4")
    df.loc[df["station_id"] == selected, "size"] = df["size"].max() * 1.5
    return df


# ---------------------------------------------------------------- panel boczny
st.sidebar.title("Ustawienia")
mode = st.sidebar.radio("Źródło danych", [SIM] + ([LOCAL] if local_available else []))
if not local_available:
    st.sidebar.caption("Tryb lokalnych danych jest niedostępny: brak plików data/processed/features.parquet i pogody.")
station = st.sidebar.selectbox("Stacja", sorted(art.stations), index=0)
day = st.sidebar.date_input("Data", value=date(2025, 6, 15), min_value=date(2024, 2, 1), max_value=date(2026, 12, 31))
hour = st.sidebar.slider("Godzina", 0, 23, 17)
target = pd.Timestamp(day) + pd.Timedelta(hours=hour)

if mode == SIM:
    temperature = st.sidebar.slider("Temperatura (°C)", -10, 35, 18)
    rain = st.sidebar.slider("Opad w ostatnich 3 godzinach (mm)", 0.0, 12.0, 0.0, 0.5)
    wind = st.sidebar.slider("Wiatr (km/h)", 0, 40, 10)
    level = st.sidebar.slider("Poziom popytu (mnożnik historii)", 0.5, 4.0, 1.0, 0.05)


def build_inputs(station_id: str) -> tuple[list, list[dict], float | None]:
    if mode == SIM:
        return simulate_history(station_id, target, level=level, rain_mm=rain), simulate_weather(temperature, rain, wind), None
    payload, actual = build_sample_request(cfg, station_id, target)
    return payload["recent_departures"], payload["recent_weather"], actual


def forecast(station_id: str) -> dict:
    history, weather, actual = build_inputs(station_id)
    result = predict_one(art, station_id, target, history, weather)
    return {**result, "history": history, "actual": actual}


tab_forecast, tab_monitor, tab_model = st.tabs(["Prognoza", "Monitoring", "O modelu"])

# ---------------------------------------------------------------- zakładka: prognoza
with tab_forecast:
    st.title("🚲 Prognoza popytu na rowery miejskie")
    if mode == SIM:
        st.info("**Tryb symulacji:** historia odjazdów i pogoda są **syntetyczne** (nie pochodzą z danych Citi Bike). Pokazują, jak model reaguje na zmianę godziny, pogody i poziomu popytu. To nie jest prognoza dla prawdziwej stacji.")
    try:
        res = forecast(station)
    except (UnknownStation, InvalidRequest, ValueError) as exc:
        st.error(f"Nie można policzyć prognozy: {exc}")
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("Prognoza średnia (odjazdy w godzinie)", f"{res['forecast_mean']:.1f}")
    c2.metric(f"Prognoza kwantylowa (q = {res['quantile']:.2f})", f"{res['forecast_quantile']:.1f}", help="W ok. 75% takich godzin popyt nie przekroczy tej wartości. Do planowania zapasu rowerów używaj tej liczby, bo zaniżenie prognozy (pusta stacja) kosztuje więcej niż zawyżenie.")
    c3.metric("Rzeczywisty popyt", "—" if res["actual"] is None else f"{res['actual']:.0f}", help="Tylko w trybie lokalnych danych (godziny ze zbiorów train i valid; model uczył się też na tych danych, więc to nie jest ocena dokładności).")
    st.caption(f"Stacja {station}, godzina {target:%Y-%m-%d %H:%M} (czas lokalny Nowego Jorku). Cechy bez wartości: {', '.join(res['missing_features']) or 'brak'}.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Ostatnie 72 godziny przed prognozą")
        recent = pd.Series([np.nan if v is None else v for v in res["history"][-72:]], index=pd.date_range(end=target - pd.Timedelta(hours=1), periods=72, freq="h"), name="odjazdy")
        st.line_chart(recent)
    with right:
        st.subheader("Stacje na mapie")
        st.map(stations_frame(selected=station), latitude="lat", longitude="lon", size="size", color="color")

    st.subheader("Priorytety dla wszystkich stacji w wybranej godzinie")
    if st.button("Oblicz prognozy dla wszystkich stacji (kilkanaście sekund)"):
        rows, progress = [], st.progress(0.0)
        ids = sorted(art.stations)
        for i, sid in enumerate(ids, 1):
            try:
                r = forecast(sid)
                rows.append({"stacja": sid, "prognoza średnia": round(r["forecast_mean"], 1), "prognoza kwantylowa": round(r["forecast_quantile"], 1)})
            except (InvalidRequest, ValueError):
                pass  # stacja bez danych w tym terminie
            progress.progress(i / len(ids))
        st.session_state["ranking"] = pd.DataFrame(rows).sort_values("prognoza kwantylowa", ascending=False).reset_index(drop=True)
    if "ranking" in st.session_state:
        ranking = st.session_state["ranking"]
        st.dataframe(ranking.head(15), width="stretch")
        st.caption("Stacje z najwyższą prognozą kwantylową to kandydaci do uzupełnienia rowerami przed wybraną godziną.")

    if mode == SIM:
        st.subheader("Jak pogoda zmienia prognozę (symulacja)")
        if st.button("Pokaż wpływ temperatury i deszczu"):
            grid = []
            for t_c in (0, 10, 20, 30):
                row = {"temperatura (°C)": t_c}
                for mm in (0.0, 3.0, 8.0):
                    hist = simulate_history(station, target, level=level, rain_mm=mm)
                    row[f"opad {mm:g} mm"] = predict_one(art, station, target, hist, simulate_weather(t_c, mm, wind))["forecast_mean"]
                grid.append(row)
            st.line_chart(pd.DataFrame(grid).set_index("temperatura (°C)"))
            st.caption("Dla ustawionych wyżej: stacji, godziny, wiatru i poziomu popytu. Historia popytu w ostatnich godzinach też uwzględnia deszcz.")

# ---------------------------------------------------------------- zakładka: monitoring
with tab_monitor:
    st.title("Monitoring po wdrożeniu")
    report_path = reports / "drift_report.json"
    if not report_path.exists():
        st.info("Brak raportu. Uruchom w terminalu: `python -m src.monitoring`.")
    else:
        rep = read_json(report_path)
        banner = {"ok": st.success, "watch": st.warning, "retrain": st.error}[rep["recommendation"]]
        banner({"ok": "Rekomendacja: bez działań. Dryf i jakość w normie.", "watch": "Rekomendacja: obserwować. Wykryto dryf cech lub pojedyncze alarmy, ale bez kolejnych miesięcy z alarmem.", "retrain": "Rekomendacja: RETRENING. Alarmy w kolejnych miesiącach."}[rep["recommendation"]])
        months = pd.DataFrame(rep["months"])
        if not months.empty:
            months["cechy z dryfem"] = months["drifting_features"].map(len)
            st.dataframe(months.drop(columns=["drifting_features"]), width="stretch")
        drift_csv = reports / "drift_by_month.csv"
        if drift_csv.exists():
            ks = pd.read_csv(drift_csv).pivot(index="feature", columns="month", values="ks")
            st.subheader("Statystyka KS cech (rozkład w nowym miesiącu kontra ten sam miesiąc rok wcześniej)")
            st.dataframe(ks.style.background_gradient(cmap="Reds", vmin=0, vmax=0.3).format("{:.3f}"), width="stretch")
            st.caption(
                f"Dryf cechy: KS powyżej {rep['thresholds']['ks_stat_threshold']} (silny: powyżej {rep['thresholds'].get('strong_ks_stat_threshold', '-')}) i p-value poniżej {rep['thresholds']['ks_p_threshold']}. Miesiąc ma status uwaga przy umiarkowanym dryfie co najmniej {rep['thresholds']['min_flagged_features']} cech, a alarm przy silnym dryfie tylu cech albo spadku jakości modelu.")
        if rep.get("plan"):
            with st.expander("Plan retreningu"):
                st.write(rep["plan"])

# ---------------------------------------------------------------- zakładka: o modelu
with tab_model:
    st.title("O modelu")
    meta = art.meta
    st.markdown(
        f"**Model:** {meta['model']} (prognoza średniej) i {meta['decision_model']} (kwantyl {meta['quantile']}). "
        f"**Uczony na:** {', '.join(meta['trained_on'])} ({meta['training_rows']:,} wierszy, dane do {meta['training_hour_max'][:10]}). "
        f"**Cechy:** {len(meta['feature_names'])}. **Stacje:** {len(art.stations)}.".replace(",", " ")
    )
    test_path = reports / "test_results.json"
    if test_path.exists():
        res_test = read_json(test_path)
        h, d = res_test["headline"], res_test["decision"]
        st.subheader("Ocena końcowa na zbiorze testowym (użytym jednorazowo)")
        a, b, c = st.columns(3)
        a.metric("MAE modelu", f"{h['model']['mae']:.2f}", help=f"Przedział 95%: {h['model']['mae_ci95']}")
        b.metric("MAE baseline'u", f"{h['baseline']['mae']:.2f}")
        c.metric("Poprawa względem baseline'u", f"{h['improvement_vs_baseline_pct']['point']:.1f}%", help=f"Przedział 95%: {h['improvement_vs_baseline_pct']['ci95']}")
        st.caption(f"Koszt decyzji przy założeniu zaniżenie:zawyżenie = {d['ratio']:g}:1 obniżony o {d['saving_quantile_vs_baseline_pct']['point']:.0f}% względem baseline'u dzięki prognozie kwantylowej (pokrycie kwantyla {d['coverage_quantile_model']:.1%}).")
    with st.expander("Hiperparametry i wersje bibliotek"):
        st.json({"hiperparametry": meta["hyperparameters"], "pakiety": meta["packages"], "rozmiar_modelu_mb": meta["model_size_mb"]})
    st.subheader("Ograniczenia")
    st.markdown(
        "- Model prognozuje popyt na następną godzinę i działa tylko dla 150 stacji, na których był uczony.\n"
        "- Do prognozy potrzebna jest historia: 672 godziny odjazdów (4 tygodnie) i 24 godziny pogody z przeszłości.\n"
        "- Pogoda to pogoda zaobserwowana, a nie prognoza. W działającym systemie trzeba by korzystać z bieżących odczytów.\n"
        "- Sezonowość drugiej połowy roku jest wyuczona z jednego roku (2024).\n"
        "- Proporcja kosztów 3:1 (zaniżenie droższe niż zawyżenie) to założenie biznesowe."
    )

st.sidebar.divider()
st.sidebar.caption("Projekt edukacyjny. Nie jest powiązany z Citi Bike ani Lyft. Dane Citi Bike nie są częścią repozytorium (licencja).")