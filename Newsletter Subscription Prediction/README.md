# Projekt Predykcji Subskrybcji Newslettera

### Baza danych:
https://www.kaggle.com/datasets/saidnizam/messy-e-commerce-dataset?select=customers.csv

### Cel:
Predykcja subskrybcji newslettera

### Opis

Projekt end-to-end analizujący dane transakcyjne i demograficzne klientów sklepu 
e-commerce w celu przewidzenia, czy klient zapisze się na newsletter. Dane pochodzą 
z publicznego zbioru na Kaggle, celowo przygotowanego jako "brudny" (duplikaty, braki 
danych, niespójne formaty), co wymagało pełnego procesu czyszczenia przed dalszą analizą.

Projekt podzielony jest na cztery etapy:

1. **Czyszczenie danych** – usunięcie duplikatów, obsługa braków danych, weryfikacja 
   spójności typów i formatów.
2. **Transformacja i inżynieria cech** – łączenie tabeli klientów z danymi transakcyjnymi, 
   tworzenie nowych cech (m.in. liczba transakcji, łączna wartość zakupów, średnia wartość 
   transakcji, liczba unikalnych produktów, staż klienta).
3. **Eksploracyjna analiza danych (EDA)** – analiza rozkładów zmiennych, korelacji z targetem 
   oraz zależności geograficznych i demograficznych względem subskrypcji.
4. **Modelowanie** – regresja logistyczna z walidacją krzyżową (5-fold, stratyfikowaną) 
   oraz interpretacja wpływu poszczególnych cech metodą Ceteris Paribus.

**Wyniki:** model osiąga wysoką i stabilną skuteczność (Accuracy: 0.962 ± 0.007, 
ROC AUC: 0.993 ± 0.005 w walidacji krzyżowej). Tak wysoka i konsekwentna separowalność 
klas sugeruje, że zbiór danych ma charakter syntetyczny, a subskrypcja jest silnie 
zdeterminowana przez dostępne cechy zakupowe — na danych rzeczywistych realistyczne 
byłoby oczekiwanie znacznie niższej skuteczności.

**Narzędzia:** Python, pandas, scikit-learn, matplotlib, statsmodels.

**Dodakowo:** utils.py - zawierający customowe funkcje