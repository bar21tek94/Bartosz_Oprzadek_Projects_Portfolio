# Prognoza popytu na rowery miejskie (Citi Bike, Nowy Jork)

Projekt zaliczeniowy kursu Data Science (DS02-05-26, LearnIT).

## Podsumowanie

Projekt przewiduje **liczbę wypożyczeń rowerów ze stacji w następnej godzinie** (prognoza średnia i kwantylowa) dla 150 najruchliwszych stacji Citi Bike w Nowym Jorku,
na podstawie historii popytu, kalendarza i pogody. Prognoza służy do planowania rozwożenia rowerów: pusta stacja kosztuje więcej niż nadmiar rowerów.

Model końcowy (LightGBM) oceniono **jednorazowo** na zbiorze testowym (lipiec-grudzień 2025), którego wcześniej nie używano do żadnych decyzji.
Myli się średnio o 3,12 odjazdu na godzinę wobec 4,17 dla prostej reguły odniesienia (poprawa o 25,3%) i jest od niej lepszy na wszystkich 150 stacjach.
Prognoza kwantylowa obniża koszt decyzji o 31% względem tej reguły. Projekt zawiera potok danych, modele, API (FastAPI, Docker), demo (Streamlit), monitoring dryfu danych,
110 testów automatycznych oraz skrypty, które odtwarzają wyniki jedną komendą (potwierdzone na drugim komputerze).

| miara (test: lipiec-grudzień 2025) | model końcowy (LightGBM) | baseline (średnia z tej samej godziny z 4 tygodni) |
|---|---|---|
| MAE (średni błąd bezwzględny, odjazdy na godzinę) | **3,12** (przedział 95%: 2,86-3,35) | 4,17 (3,96-4,43) |
| poprawa MAE | **25,3%** (19,8-31,4%) | |
| koszt decyzji na 1000 godzin stacji (zaniżenie 3 razy droższe od zawyżenia) | **5 288** (prognoza kwantylowa) | 7 617 |
| pokrycie kwantyla 0,75 | 74,8% | |

Przedziały 95% pochodzą z bootstrapu blokowego po tygodniach. Zastrzeżenia (m.in. jeden sezon w teście, założenie kosztów 3:1) opisano w sekcji [Ograniczenia i ujawnienia](#10-ograniczenia-i-ujawnienia).

## Spis treści

- [1. Problem i metryka sukcesu](#1-problem-i-metryka-sukcesu)
- [2. Dane i karta danych](#2-dane-i-karta-danych)
- [3. Metoda](#3-metoda)
- [4. Wyniki](#4-wyniki)
- [5. Karta modelu](#5-karta-modelu)
- [6. Wdrożenie](#6-wdrożenie)
- [7. Green IT](#7-green-it)
- [8. Uruchomienie i odtwarzalność](#8-uruchomienie-i-odtwarzalność)
- [9. Struktura repozytorium](#9-struktura-repozytorium)
- [10. Ograniczenia i ujawnienia](#10-ograniczenia-i-ujawnienia)
- [11. Dalsze kroki](#11-dalsze-kroki)
- [12. Licencje, źródła i uwagi](#12-licencje-źródła-i-uwagi)

## 1. Problem i metryka sukcesu

- **Problem:** operator systemu rowerów miejskich przewozi rowery między stacjami. Potrzebuje wiedzieć z wyprzedzeniem, ile rowerów będzie wypożyczanych na stacji w najbliższej godzinie.
- **Koszt błędów:** zaniżona prognoza oznacza pustą stację i utracone przejazdy (FN), zawyżona oznacza niepotrzebny przewóz (FP). **Założenie biznesowe:** zaniżenie jest 3 razy droższe niż zawyżenie.
  Przy takich kosztach optymalną prognozą jest **kwantyl 0,75** rozkładu popytu (kwantyl = koszt zaniżenia / (koszt zaniżenia + koszt zawyżenia)).
- **Metryki:** MAE i dewiancja Poissona (jakość prognozy), koszt asymetryczny i pokrycie kwantyla (decyzja).
- **Punkt odniesienia (baseline):** średnia z tej samej godziny z ostatnich 4 tygodni, czyli najlepsza z czterech prostych reguł na walidacji.
- **Reguła wyboru modelu zapisana z góry** w `config/config.yaml`: najniższy MAE na walidacji, a przy różnicy poniżej 1% wygrywa prostszy model.
- **Rekomendacja w liczbach:** do planowania zapasu używać prognozy kwantylowej (obniża koszt o 17% względem prognozy średniej i o 31% względem baseline'u). Wrażliwość na założenie kosztów (walidacja): oszczędność względem prognozy średniej wynosi 6,5% przy proporcji 2:1, 17% przy 3:1, 33% przy 5:1 i 55% przy 10:1.

## 2. Dane i karta danych

| | |
|---|---|
| **Źródło** | Citi Bike System Data, https://citibikenyc.com/system-data (miesięczne archiwa z przejazdami) |
| **Licencja i warunki** | Citi Bike Data Sharing Policy, https://citibikenyc.com/data-sharing-policy. Zakazane jest m.in. publikowanie danych jako samodzielnego zbioru, używanie znaków towarowych i sugerowanie powiązań. **Dane nie są częścią tego repozytorium.** |
| **Zakres** | styczeń 2024 - grudzień 2025: 24 archiwa (17,6 GB skompresowane), ok. 90,1 mln przejazdów |
| **Pobieranie** | kodem: `src/prepare_data.py`, z sumami SHA-256 zapisanymi w `reports/data_manifest.json` |
| **Pogoda** | Open-Meteo Historical Weather API, https://open-meteo.com (temperatura, opad, wiatr; godzinowo, Nowy Jork). Warunki użycia i atrybucja: https://open-meteo.com/en/terms |
| **Święta** | pakiet Python `holidays` (USA, stan Nowy Jork) |
| **Dane osobowe** | brak: dane przejazdów są zagregowane do liczby odjazdów na stację i godzinę |

**Jednostka analizy:** panel stacja × godzina (2 617 888 wierszy, 150 stacji wybranych wyłącznie na podstawie okresu treningowego). Cel: `departures` (odjazdy w godzinie). Godziny bez wypożyczeń mają zera, ale tylko w okresie działania stacji.

**Podział chronologiczny (zapisany w `config.yaml` przed jakąkolwiek analizą):**

| zbiór | okres | wiersze | do czego służy |
|---|---|---|---|
| train | 2024-01-01 - 2025-03-31 | 1 636 413 | uczenie i strojenie (walidacja krzyżowa w czasie) |
| valid | 2025-04-01 - 2025-06-30 | 327 600 | wybór modelu |
| test | od 2025-07-01 | 653 875 | jednorazowa ocena końcowa |

**Jakość danych i czyszczenie:** 0,056% przejazdów bez stacji startowej (pominięte), brak błędnych dat; usunięto 597 godzin stacja-godzina, które nie istnieją lub się powtarzają przy zmianie czasu;
7 stacji ma krótsze okno (3 otwarte w 2024 r., 4 bez przejazdów od pewnego momentu w 2025 r.). Kontrole po każdym kroku są w `reports/data_checks.json`.

**Znane ograniczenia danych:**
- dane zawierają tylko odbyte przejazdy, więc popyt przy pustej stacji jest niewidoczny (zero nie zawsze oznacza brak chętnych),
- czas jest lokalny, bez strefy czasowej,
- dostawca może zmienić lub wycofać pliki (dlatego sumy SHA-256 i kontrola przy każdym pobraniu),
- średnia prędkość wiatru w danych pogodowych z 2025 r. jest niższa niż w 2024 r. w 11 z 12 miesięcy (o 8-37%), co może wskazywać na zmianę źródła lub sposobu liczenia w archiwum pogodowym (nie zweryfikowano).

## 3. Metoda

1. **Cechy (33), wyłącznie z przeszłości:** kalendarz i święta (11); historia popytu: opóźnienia 1-336 godzin, średnie kroczące, średnia z tej samej godziny z 4 tygodni (11); pogoda z poprzednich godzin (6); położenie i "wiek" stacji (5).
   Test automatyczny zmienia całą przyszłość i sprawdza, że cechy wcześniejszych godzin się nie zmieniają.
2. **Uczciwa walidacja:** podział przed transformacją, dopasowanie obróbki wyłącznie na treningu (`Pipeline`), strojenie w walidacji krzyżowej **w czasie** wewnątrz treningu (3 bloki po 61 dni), wszystkie próby w `reports/tuning_log.csv`,
   wybór modelu na osobnym zbiorze walidacyjnym, zbiór testowy zamrożony.
3. **Modele:** regresja Poissona, LightGBM (cel Poissona) i sieć neuronowa MLP (na procesorze). Dodatkowo LightGBM kwantylowy (kwantyl 0,75).
4. **Strojenie:** 5 prób dla regresji, 12 dla LightGBM i 4 dla sieci, na losowych 15% wierszy treningowych.
5. **Wybór modelu na walidacji:**

   | model | MAE (walidacja) |
   |---|---|
   | **LightGBM (wybrany)** | **3,229** |
   | stacking trzech modeli | 3,295 |
   | sieć MLP | 3,311 |
   | regresja Poissona | 3,453 |
   | baseline (średnia z 4 tygodni) | 4,428 |

6. **Wyjaśnialność (SHAP):** historia popytu 71,7% wpływu, kalendarz 18,0%, pogoda 8,3%, stacja 2,0%. Najważniejsze cechy: średnia z tej samej godziny z 4 tygodni (36%) i popyt z ostatniej godziny (17%).
   Model reaguje więc na poziom historii stacji, a nie na jej nazwę.

## 4. Wyniki

### 4.1 Zbiór testowy (lipiec-grudzień 2025, 653 875 godzin stacji, 27 tygodni)

| miara | model końcowy | baseline |
|---|---|---|
| MAE | **3,116** (2,855-3,347) | 4,173 (3,962-4,429) |
| RMSE | 4,835 | 6,626 |
| dewiancja Poissona | 1,784 | 3,266 |
| odchylenie (bias) | -0,129 | +0,730 |
| poprawa MAE względem baseline'u | **25,3%** (19,8-31,4%) | |

Wynik jest spójny z walidacją (poprawa 27,1%). Model jest lepszy od baseline'u na **wszystkich 150 stacjach** (poprawa na stację: mediana 23,3%, 10. percentyl 18,9%, 90. percentyl 33,7%), w każdym miesiącu testu i w każdym sprawdzanym segmencie.
Kalibracja: średnia prognoza zgadza się ze średnim popytem w dziesięciu grupach prognozy.

### 4.2 Koszt decyzji (zaniżenie 3 razy droższe od zawyżenia)

| prognoza | koszt na 1000 godzin stacji |
|---|---|
| baseline | 7 617 |
| model, prognoza średnia | 6 361 |
| **model, prognoza kwantylowa (q = 0,75)** | **5 288** (pokrycie kwantyla 74,8%) |

Prognoza kwantylowa obniża koszt o 16,9% względem prognozy średniej (przedział 95%: 13,7-19,6%) i o 30,6% względem baseline'u (27,1-33,6%).

### 4.3 Błędy w segmentach

| segment (test) | MAE model | MAE baseline | poprawa |
|---|---|---|---|
| dzień roboczy / dzień wolny | 3,16 / 3,02 | 4,02 / 4,50 | 21,3% / 33,0% |
| szczyt poranny / popołudniowy / pozostałe godziny | 3,67 / 5,13 / 2,54 | 4,97 / 7,29 / 3,30 | 26,2% / 29,5% / 22,9% |
| deszcz / sucho | 2,91 / 3,09 | 5,60 / 3,94 | 48,0% / 21,5% |
| lipiec ... grudzień | 3,54 ... 1,98 | 4,32 ... 3,29 | od 12,8% (sierpień) do 39,8% (grudzień) |

## 5. Karta modelu

- **Przeznaczenie:** prognoza liczby odjazdów ze stacji w następnej godzinie do planowania rozwożenia rowerów. Wejście: 672 godziny odjazdów (4 tygodnie) i 24 godziny pogody sprzed prognozowanej godziny.
- **Poza zakresem:** inne miasta i systemy, stacje spoza listy 150, horyzont dłuższy niż 1 godzina, decyzje dotyczące osób.
- **Model:** LightGBM (cel Poissona) oraz jego wersja kwantylowa (kwantyl 0,75). Wersja końcowa uczona od nowa na train + valid (styczeń 2024 - czerwiec 2025) z hiperparametrami ze strojenia; metadane (dane, wersje bibliotek, odciski) w `models/metadata.json`.
- **Skuteczność:** patrz sekcja [Wyniki](#4-wyniki).
- **Ograniczenia:** model lekko zaniża popyt w szczytach (-0,3 do -0,4 odjazdu), co koryguje prognoza kwantylowa, a w deszczu lekko zawyża (+0,3). Pozostałe ograniczenia w sekcji [Ograniczenia i ujawnienia](#10-ograniczenia-i-ujawnienia).
- **Uwagi etyczne:** dane są zagregowane i nie dotyczą osób. Alokacja rowerów według popytu może faworyzować okolice o wysokim popycie kosztem rzadziej używanych stacji; model nie uwzględnia sprawiedliwości dostępu.
- **Utrzymanie:** monitoring po wdrożeniu (sekcja 6.4) i zaplanowany retrening po zebraniu drugiego roku danych.

## 6. Wdrożenie

### 6.1 API (FastAPI)

`POST /predict` (prognoza średnia i kwantylowa), `GET /health`, `GET /model/info`. Wejście jest walidowane (Pydantic), a cechy liczone z historii w zapytaniu **tym samym kodem co w treningu** (test sprawdza identyczność).
Uruchomienie: `make api` albo `.\tasks.ps1 api`, dokumentacja interaktywna: http://127.0.0.1:8000/docs. Przykładowe zapytanie z lokalnych danych (tylko train i valid) tworzy `python -m src.sample_request`.

### 6.2 Docker

```
docker build -t citibike-api .
docker run --rm -p 127.0.0.1:8000:8000 citibike-api
```

Obraz `python:3.14-slim` ma 743 MB, nie zawiera danych (tylko kod, konfigurację i modele) i działa jako zwykły użytkownik. Prognoza z kontenera jest identyczna z lokalną.

### 6.3 Demo (Streamlit)

`make app` albo `.\tasks.ps1 app` (adres http://localhost:8501; aplikacja nasłuchuje tylko na własnym komputerze, statystyki użycia są wyłączone). Zakładki: Prognoza, Monitoring, O modelu.
- **Tryb symulacji** używa danych **syntetycznych**: historia popytu jest generowana, a "rozmiar" stacji jest losowy i nie odzwierciedla jej prawdziwej ruchliwości. Prognozy ilustrują więc reakcję modelu na godzinę, pogodę i poziom popytu, a nie popyt prawdziwych stacji.
- **Tryb lokalnych danych** (dostępny, gdy dane są na dysku) używa prawdziwej historii z okresów train i valid. Przykład: stacja 6140.05, 2025-06-15, godz. 17: prognoza 32,0 (kwantyl 37,1), rzeczywiście 34. Ta godzina należy do danych, na których uczył się model końcowy, więc to ilustracja działania, a nie ocena dokładności.

### 6.4 Monitoring po wdrożeniu

`src/monitoring.py` porównuje rozkłady cech w nowych miesiącach z **tym samym miesiącem rok wcześniej** testem Kolmogorowa-Smirnowa (statystyka KS od 0 do 1) i sprawdza jakość modelu. O dryfie decyduje wielkość statystyki KS
(umiarkowany > 0,10, silny > 0,25), a nie samo p-value, które przy milionach wierszy jest zawsze bliskie zera. Jakość mierzy błąd standaryzowany (MAE przez pierwiastek ze średniego popytu) oraz przewaga nad baseline'em.

Status miesiąca: **ok**, **uwaga** (umiarkowany dryf co najmniej 3 cech) albo **alarm** (silny dryf co najmniej 3 cech lub spadek jakości). Retrening rekomendujemy po 2 kolejnych miesiącach z alarmem.
Raport: `reports/drift_report.json`, podgląd w zakładce Monitoring aplikacji i w notatniku 06.

**Wyniki za lipiec-grudzień 2025:** wszystkie 6 miesięcy ma status **uwaga**, rekomendacja to **obserwować** (bez retreningu).

| grupa cech | KS: min - max | dryf umiarkowany | dryf silny |
|---|---|---|---|
| opóźnienia popytu (5 cech) | 0,004 - 0,103 | 1 z 30 | 0 |
| poziom popytu: średnie kroczące (2 cechy) | 0,054 - 0,177 | 8 z 12 | 0 |
| pogoda (4 cechy) | 0,060 - 0,381 | 22 z 24 | 6 z 24 |

- Wszystkie przypadki silnego dryfu dotyczą cech pogodowych: średniej temperatury z doby (lipiec, wrzesień, grudzień), opadu z doby (sierpień) i wiatru (sierpień, wrzesień). Żadna cecha opisująca popyt nie przekroczyła KS 0,18.
- Średnie kroczące popytu przesunęły się umiarkowanie, zgodnie ze zmianą poziomu popytu rok do roku (ok. +4-9% w lipcu-wrześniu i ok. -10% w październiku-grudniu).
- Jakość modelu nie spadła: błąd standaryzowany 0,86-1,01 wobec 0,98 na walidacji (zmiana od -12,5% do +2,7% przy progu alarmu +25%), przewaga nad baseline'em 12,8-39,9% (próg 10%).
- Najsłabszy miesiąc to sierpień (przewaga 12,8%, dwie silne zmiany pogody i największe zawyżenie popytu przez model), ale 6 miesięcy to za mało na wnioski przyczynowe.

**Wniosek:** monitoring wykrył zmiany wejść (głównie pogody i poziomu popytu), a kontrola jakości potwierdziła, że model sobie z nimi radzi. Retrening nie jest teraz potrzebny.
Rekomendujemy comiesięczne uruchamianie monitoringu i zaplanowany retrening po zebraniu drugiego roku danych (sezonowość drugiej połowy roku jest wyuczona z jednego roku).

**Zmiana reguł po pierwszym uruchomieniu (ujawnienie).** Pierwsza wersja reguł dawała alarm przy samym umiarkowanym dryfie i oceniała jakość względnym błędem (MAE przez średni popyt). Dała alarm i rekomendację retreningu we wszystkich 6 miesiącach,
mimo że model działał bardzo dobrze. Analiza wykazała dwie wady: (1) błąd względny rośnie przy niskim popycie nawet dla idealnego modelu (w grudniu +25% względem walidacji, podczas gdy błąd standaryzowany był o 12% lepszy),
oraz (2) sam dryf wejść (naturalne różnice pogody i poziomu popytu między latami) nie świadczy o pogorszeniu modelu. Reguły zmieniono (błąd standaryzowany, poziomy dryfu, retrening dopiero po kolejnych alarmach).
Zmiana dotyczy wyłącznie monitoringu i nie wpływa na model ani na wyniki oceny końcowej.

## 7. Green IT

Czasy z komputera z procesorem AMD Ryzen 7 4700U (zbiór treningowy 1,64 mln wierszy). Zużycia energii nie mierzono.

| model | MAE (walidacja) | trening | predykcja na 100 tys. wierszy | rozmiar modelu |
|---|---|---|---|---|
| regresja Poissona | 3,453 | 19 s | 0,11 s | 0,01 MB |
| **LightGBM (wybrany)** | **3,229** | 45 s | 1,99 s | 5,9 MB |
| sieć MLP | 3,311 | 109 s | 0,17 s | 0,55 MB |

- **Świadomy wybór:** LightGBM obniża MAE o 6,5% względem regresji kosztem 2,4 razy dłuższego treningu i modelu o rozmiarze 5,9 MB. Przy pojedynczych zapytaniach w API koszt czasu jest pomijalny, a poprawa dokładności wyraźna.
  Sieć jest wolniejsza w treningu i mniej dokładna niż LightGBM. Stacking (4 modele) poprawy nie dał (-2,0%), więc odrzucono go na rzecz jednego modelu.
- **Optymalizacje:** strojenie na 15% losowych wierszy, przetwarzanie archiwów miesiąc po miesiącu (porcjami), cache agregatów, obraz Dockera `python:3.14-slim` (743 MB), aplikacje uruchamiane jako zwykły użytkownik.
  Model końcowy: trening 67 s (prognoza średnia) i 87 s (kwantyl), pliki 5,9 MB i 5,0 MB.
- **Czasy zależą od sprzętu:** na drugim komputerze (inny procesor) ten sam trening trwał wyraźnie krócej (LightGBM 17 s zamiast 45 s, model końcowy 20 s i 25 s zamiast 67 s i 87 s).

## 8. Uruchomienie i odtwarzalność

Wymagania: Python 3.14, ok. 25 GB wolnego miejsca i internet (dane 17,6 GB).

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Windows PowerShell (Linux/macOS: source .venv/bin/activate)
python -m pip install -r requirements.txt
```

| cel | `make` | Windows bez `make` |
|---|---|---|
| szybki test środowiska (3 miesiące danych) | `make smoke` | `.\tasks.ps1 smoke` |
| odtworzenie wyników od zera i porównanie z repozytorium | `make all` | `.\tasks.ps1 all` |
| testy (110) | `make test` | `.\tasks.ps1 test` |
| API / demo / Docker | `make api` / `make app` / `make docker` | `.\tasks.ps1 api` / `app` / `docker` |

**Jak działa odtwarzanie.** `make all` wykonuje: dane, cechy, wybór modelu, trening, ocenę na teście, monitoring, porównanie z oficjalnymi wynikami i testy. Wszystkie wyniki zapisuje do osobnych katalogów
(`reports_reproduction/`, `models_reproduction/`; konfiguracja `config/config_reproduce.yaml`), więc oficjalne wyniki w repozytorium i blokada testu zostają nietknięte, a odtworzenie można powtarzać.
Strojenie hiperparametrów (ok. 15 minut) jest zapisane w `reports/tuning_log.csv` i nie jest powtarzane (`make tune` powtórzy je na życzenie).
Na końcu `python -m src.reproduce compare` porównuje:
- sumy SHA-256 pobranych archiwów z `reports/data_manifest.json`,
- pogodę: surowy plik z API zawiera zmienne metadane odpowiedzi, więc porównywany jest odcisk samej zawartości godzinowej (`reports/weather_fingerprint.json`),
- kluczowe metryki oceny końcowej, z tolerancją na drobne różnice numeryczne między komputerami.

**Weryfikacja na drugim komputerze (Windows):** pełne odtworzenie trwało ok. 17 minut łącznie z pobraniem 17,6 GB. Wszystkie 24 archiwa miały te same sumy SHA-256, wybrano te same 150 stacji i te same rozmiary zbiorów,
a metryki oceny końcowej były identyczne do czwartego miejsca po przecinku (MAE 3,1162 i 4,1734, poprawa 25,33%, koszt 5288 i 7617, pokrycie 74,8%). Raport monitoringu też był identyczny.
Różnice dotyczą tylko wyników pośrednich: MAE sieci MLP na walidacji różni się między komputerami o ok. 1% (3,287 wobec 3,311), a regresji i LightGBM o 0,0001-0,0002. Wybór modelu i wynik końcowy to nie zmienia.

**Najczęstsze problemy (Windows):**
- `running scripts is disabled`: w tym oknie PowerShella wpisz `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` (zmiana obowiązuje tylko do zamknięcia okna).
- `CERTIFICATE_VERIFY_FAILED ... certificate has expired`: pobieranie używa aktualnych certyfikatów z pakietu `certifi`; sprawdź też datę i godzinę w systemie oraz zaktualizuj Windows.
- `make` nie jest zainstalowany: użyj `tasks.ps1`. Przy ścieżkach ze spacjami lepiej używać `tasks.ps1` niż `make`.
- Skopiowane środowisko `.venv` nie działa w nowym miejscu: utwórz nowe i zainstaluj pakiety.
- Aplikacja Streamlit zgłasza zajęty port: `python -m streamlit run app/streamlit_app.py --server.port 8502`.

## 9. Struktura repozytorium

```
config/         config.yaml (parametry i reguły zapisane z góry), config_smoke.yaml, config_reproduce.yaml
src/            prepare_data, external, features, baselines, metrics, cv, models, tune, select_model, stacking, decision, explain,
                uncertainty, train, evaluate, predict, export_artifacts, sample_request, simulation, monitoring, reproduce
api/app.py      API FastAPI (/predict, /health, /model/info)
app/            demo Streamlit
notebooks/      01_eda, 02_feature_engineering, 03_modeling, 04_model_analysis, 05_final_evaluation, 06_monitoring
models/         model.joblib, model_quantile.joblib, metadata.json, stations.json
reports/        wyniki (tuning_log.csv, model_selection.json, test_results.json, test_evaluation_lock.json,
                data_manifest.json, weather_fingerprint.json, drift_report.json, ...)
tests/          110 testów pytest (dane syntetyczne, w tym testy API i aplikacji)
scripts/        narzędzia pomocnicze (clean.py, fix_makefile.py)
docs/           streszczenie.md (jedna strona dla nietechnicznego odbiorcy)
Dockerfile, Makefile, tasks.ps1, requirements.txt, requirements-api.txt
```

Dane (`data/`) nie są częścią repozytorium (licencja Citi Bike); katalog jest tworzony przez kod.

## 10. Ograniczenia i ujawnienia

**Ocena i uczciwość walidacji**
- **Zbiór testowy (lipiec-grudzień 2025) użyto jednorazowo** do oceny końcowej (2026-11-18). Zapis jest w `reports/test_evaluation_lock.json` (bez wymuszenia powtórzenia). `src/evaluate.py` odmawia kolejnego uruchomienia i przed oceną sprawdza w `models/metadata.json`,
  że model uczył się wyłącznie na zbiorach train i valid (dane do 2025-06-30). Ocena w katalogu odtworzenia jest osobna i nie narusza tej zasady.
- Kolejność prac: (1) podział chronologiczny zapisany w `config.yaml` przed jakąkolwiek analizą; (2) strojenie wyłącznie na treningu; (3) wybór modelu na walidacji według reguły zapisanej z góry; (4) decyzja o modelu końcowym zapisana w `config.yaml` (`final`) przed użyciem testu;
  (5) ponowne dopasowanie na train + valid; (6) jednorazowa ocena na teście.
- Przy pierwszej kontroli podziału obejrzano średni popyt i udział zer w zbiorze testowym. Nie wpłynęło to na żadną decyzję projektową.
- Stacking trzech modeli został przetestowany i odrzucony na podstawie reguły z góry (gorszy o 2,0% na walidacji).
- **Zbiór walidacyjny to jeden sezon** (wiosna, 13 tygodni), a zbiór testowy to druga połowa jednego roku.

**Modelowanie**
- Strojenie robiono na losowych 15% wierszy treningowych, a ostateczne modele uczono na całości. W prognozach out-of-fold na pełnych danych LightGBM był nieco gorszy (MAE 2,617 wobec 2,592 w strojeniu), a sieć wyraźnie gorsza (2,867 wobec 2,664),
  więc hiperparametry (zwłaszcza `min_child_samples` i wielkość sieci) mogłyby wymagać ponownego strojenia na pełnych danych.
- Najlepsze konfiguracje LightGBM i sieci leżały na brzegu przeszukiwanej siatki, a drugiej rundy strojenia nie wykonano.
- Sezonowość drugiej połowy roku jest wyuczona z jednego roku (2024), bo miesiące od lipca do grudnia występowały w danych treningowych tylko raz. W teście widać sezonowe odchylenie (zawyżanie latem, zaniżanie jesienią).
- Wynik sieci MLP różni się między komputerami o ok. 1% (patrz sekcja 8). Wynik LightGBM jest powtarzalny.
- Nowe stacje (zimny start) nie były oceniane, a model działa tylko dla 150 stacji, na których był uczony.

**Dane i założenia**
- Cechy pogodowe to pogoda zaobserwowana w poprzednich godzinach, a nie prognoza. W działającym systemie wymagałyby bieżących odczytów.
- Proporcja kosztów 3:1 (zaniżenie droższe od zawyżenia) to założenie biznesowe, a nie dana z danych. Wrażliwość sprawdzono dla 2:1, 5:1 i 10:1 (wniosek się utrzymuje, zmienia się wartość oszczędności).
- Możliwa zmiana źródła lub sposobu liczenia wiatru w archiwum pogodowym w 2025 r. (sekcja 2); nie zweryfikowano. Wiatr ma niewielki wpływ na prognozy (poza pierwszą piętnastką ważności cech).

**Wdrożenie i monitoring**
- Reguły monitoringu zmieniono po pierwszym uruchomieniu (opis w sekcji 6.4). Zmiana dotyczy wyłącznie monitoringu.
- Demo w trybie symulacji używa danych syntetycznych (sekcja 6.3).
- Wielogodzinna prognoza (horyzont dłuższy niż 1 godzina) nie jest zaimplementowana.

## 11. Dalsze kroki

- Prognoza na kilka dni: model z opóźnieniami od 168 godzin albo prognoza rekurencyjna, z nowym, nieużytym wcześniej zbiorem testowym.
- Weryfikacja wiatru drugim źródłem pogody.
- Ocena zimnego startu nowych stacji.
- Ponowne strojenie na pełnych danych (szersza siatka) i retrening po zebraniu drugiego roku danych.

## 12. Licencje, źródła i uwagi

- Data Sharing Policy: https://citibikenyc.com/data-sharing-policy. Dane Citi Bike: patrz sekcja 2 (nie są częścią repozytorium). Dane pogodowe: Open-Meteo.com (warunki w sekcji 2).
- Projekt jest edukacyjny i **nie jest powiązany z Citi Bike ani Lyft**; nazwa "Citi Bike" jest użyta wyłącznie opisowo jako źródło danych.
- Biblioteki: pandas, numpy, scikit-learn, LightGBM, SHAP, SciPy, FastAPI, Pydantic, Streamlit, holidays (pełna lista w `requirements.txt`).