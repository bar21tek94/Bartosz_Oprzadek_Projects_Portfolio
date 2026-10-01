# Predykcja anulowania rezerwacji hotelowych

Projekt zaliczeniowy kursu **Data Science DS02-05-26** (LearnIT) — porównanie
algorytmów uczenia maszynowego i wybór najlepszego modelu klasyfikacyjnego.

## Spis treści

- [Cel projektu](#cel-projektu)
- [Dane](#dane)
- [Słownik zmiennych](#słownik-zmiennych)
- [Struktura projektu](#struktura-projektu)
- [Struktura notatnika](#struktura-notatnika)
- [Wyniki](#wyniki)
- [Jak uruchomić](#jak-uruchomić)
- [Źródło danych](#źródło-danych)

## Cel projektu

Celem projektu jest zbudowanie modelu przewidującego, czy dana rezerwacja
hotelowa zostanie anulowana, zanim to nastąpi — na podstawie informacji
dostępnych w momencie składania rezerwacji (m.in. czas do przyjazdu, kanał
rezerwacji, liczba gości, rodzaj depozytu). Anulowane rezerwacje oznaczają dla
hotelu niewykorzystane pokoje i utracony przychód — model ma umożliwić
wcześniejszą reakcję (kontakt z gościem, elastyczna zmiana terminu, świadome
planowanie obłożenia).

To zadanie **klasyfikacji binarnej**: zmienna celu `is_canceled` (1 = anulowana,
0 = nieanulowana).

Priorytet biznesowy przyjęty w projekcie: **fałszywy negatyw (FN)** —
nieprzewidziana anulacja — jest kosztowniejszy niż **fałszywy pozytyw (FP)** —
błędne oznaczenie rezerwacji jako zagrożonej. FN oznacza bezpośrednią utratę
przychodu (niesprzedany pokój), FP oznacza jedynie koszt operacyjny. Ta decyzja
determinuje dobór progu klasyfikacji w dalszej części projektu.

## Dane

Zbiór danych zawiera **119 390 rezerwacji** z dwóch hoteli w Portugalii — hotelu
resortowego (Resort Hotel) i hotelu miejskiego (City Hotel), obejmujących okres
lipiec 2015 – sierpień 2017.

## Słownik zmiennych

### Zmienna celu

| Kolumna | Opis |
|---|---|
| `is_canceled` | **Zmienna celu** — czy rezerwacja została anulowana (1) czy nie (0) |

### Zmienne oryginalne

| Kolumna | Opis |
|---|---|
| `hotel` | Typ hotelu: Resort Hotel lub City Hotel |
| `lead_time` | Liczba dni między złożeniem rezerwacji a datą przyjazdu |
| `arrival_date_year` | Rok przyjazdu |
| `arrival_date_month` | Miesiąc przyjazdu |
| `arrival_date_week_number` | Numer tygodnia przyjazdu |
| `arrival_date_day_of_month` | Dzień miesiąca przyjazdu |
| `stays_in_weekend_nights` | Liczba nocy weekendowych (sob/niedz) w rezerwacji |
| `stays_in_week_nights` | Liczba nocy w tygodniu (pon-pt) w rezerwacji |
| `adults` | Liczba dorosłych w rezerwacji |
| `children` | Liczba dzieci w rezerwacji |
| `babies` | Liczba niemowląt w rezerwacji |
| `meal` | Typ wykupionego wyżywienia (BB, HB, FB, SC, Undefined) |
| `country` | Kraj pochodzenia gościa (kod ISO) |
| `market_segment` | Segment rynku / kanał pozyskania rezerwacji (Direct, Corporate, Online TA, Offline TA/TO, Groups, Complementary, Aviation) |
| `distribution_channel` | Kanał dystrybucji rezerwacji (Direct, Corporate, TA/TO, GDS) |
| `is_repeated_guest` | Czy gość był już wcześniej klientem hotelu (1/0) |
| `previous_cancellations` | Liczba wcześniejszych anulowanych rezerwacji tego gościa |
| `previous_bookings_not_canceled` | Liczba wcześniejszych nieanulowanych rezerwacji tego gościa |
| `reserved_room_type` | Kod zarezerwowanego typu pokoju (zanonimizowany) |
| `assigned_room_type` | Kod faktycznie przydzielonego typu pokoju |
| `booking_changes` | Liczba modyfikacji dokonanych w rezerwacji |
| `deposit_type` | Rodzaj depozytu: No Deposit / Refundable / Non Refund (pełna przedpłata) |
| `agent` | ID agenta biura podróży pośredniczącego w rezerwacji |
| `company` | ID firmy odpowiedzialnej za rezerwację/płatność |
| `days_in_waiting_list` | Liczba dni oczekiwania rezerwacji na potwierdzenie |
| `customer_type` | Typ klienta: Contract, Group, Transient, Transient-Party |
| `adr` | Average Daily Rate — średnia cena za dobę pobytu |
| `required_car_parking_spaces` | Liczba wymaganych miejsc parkingowych |
| `total_of_special_requests` | Liczba dodatkowych, specjalnych próśb gościa |
| `reservation_status` | Ostateczny status rezerwacji — **usunięta z modelu** (data leakage) |
| `reservation_status_date` | Data ostatniej zmiany statusu — **usunięta z modelu** (data leakage) |

### Cechy dodane w projekcie (feature engineering)

| Kolumna | Opis |
|---|---|
| `total_nights` | `stays_in_weekend_nights + stays_in_week_nights` |
| `total_guests` | `adults + children + babies` |
| `is_family` | Czy w rezerwacji jest co najmniej jedno dziecko lub niemowlę (1/0) |
| `total_previous_bookings` | `previous_cancellations + previous_bookings_not_canceled` |
| `has_agent` | Czy rezerwacja miała przypisanego agenta (1/0) — zastępuje `agent` |
| `has_company` | Czy rezerwacja miała przypisaną firmę płacącą (1/0) — zastępuje `company` |

> **Uwaga dot. `deposit_type = Non Refund`:** ta kategoria ma zaskakująco wysoki
> odsetek anulacji (99,4%). Analiza wykazała silną koncentrację w Portugalii
> (97,2%) i w kanałach Groups/Offline TA/TO (97,2%) — najpewniej odzwierciedla
> to blokowanie puli pokoi przez lokalnych pośredników, a nie indywidualną
> decyzję gościa. Szczegóły w notatniku, sekcja 6 (dodatek) i sekcja 29.1.

## Struktura projektu

```
.
├── README.md                                  ← ten plik
├── Hotel_Booking_Cancellation_Prediction.ipynb                     ← główny notatnik projektu
├── Executive_Summary_Predykcja_Anulowan.pdf   ← streszczenie dla osoby nietechnicznej
└── data/
    └── hotel_bookings.csv                     ← dane źródłowe
```

## Struktura notatnika

Notatnik jest podzielony na 32 ponumerowane sekcje odpowiadające 6 etapom
wymaganym w projekcie:

| Etap | Sekcje | Zawartość |
|---|---|---|
| 1. Definicja problemu | 0 | Cel projektu, zmienna celu, koszt FP/FN |
| 2. EDA | 3–6, 17 | Statystyki opisowe, rozkłady, macierz korelacji |
| 3. Czyszczenie danych | 7–16, 18 | Outliery, data leakage, feature engineering, duplikaty |
| 4. Podział danych | 19–20 | Train/validation/test, pipeline preprocessingu |
| 5. Modelowanie | 21–22 | Trening i strojenie 4 algorytmów (GridSearchCV, k=5) |
| 6. Ewaluacja | 23–32 | Metryki, dobór progu, wybór modelu finalnego, feature importance |

Pełny spis treści z linkami do każdej sekcji znajduje się na początku
notatnika.

## Wyniki

- **Model finalny:** Gradient Boosting
- **Wybrany próg decyzyjny:** 0,16 (zamiast domyślnego 0,5), dobrany metodą
  F-beta (beta=2) na zbiorze walidacyjnym, zgodnie z priorytetem FN > FP
- **Metryki na zbiorze testowym:** Recall 94%, Precision 48%, ROC-AUC 0,890,
  PR-AUC 0,756
- **Efekt biznesowy:** redukcja przeoczonych anulacji o 85% (z 1912 do 287 na
  zbiorze testowym) względem progu domyślnego

Pełne uzasadnienie i szczegółowa analiza — patrz notatnik (sekcje 25–32) oraz
Executive Summary.

## Jak uruchomić

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
jupyter notebook Hotel_Booking_Cancellation_Prediction.ipynb
```

Notatnik uruchamia się od góry do dołu bez błędów (`Kernel → Restart & Run All`).

## Źródło danych

Antonio, N., de Almeida, A., Nunes, L. (2019). *Hotel booking demand datasets*.
Data in Brief, 22, 41-49.
