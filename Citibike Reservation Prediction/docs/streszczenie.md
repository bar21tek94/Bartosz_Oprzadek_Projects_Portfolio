# Prognoza zapotrzebowania na rowery miejskie

**Dla kogo:** operator systemu rowerów miejskich, który codziennie przewozi rowery między stacjami.

**Problem.** Gdy na stacji zabraknie rowerów, tracimy przejazdy i zadowolenie klientów. Gdy rowerów jest za dużo, tracimy czas
i pieniądze na niepotrzebny przewóz. Potrzebna jest wiedza z wyprzedzeniem: ile rowerów ktoś będzie chciał wypożyczyć na danej stacji w najbliższej godzinie.

**Co zrobiłem.** Z dwóch lat danych o przejazdach w Nowym Jorku (ok. 90 milionów przejazdów) nauczyłem program przewidywać liczbę wypożyczeń
dla 150 najruchliwszych stacji. Program uwzględnia porę dnia, dzień tygodnia, święta, pogodę z ostatnich godzin i to, ile rowerów wypożyczano wcześniej.

**Jak sprawdziłem, że to działa uczciwie.** Dane podzieliłem w czasie: uczyłem na starszych miesiącach, wybierałem model na środkowych, a ostateczny egzamin zrobiłem **jeden raz**
na najnowszych miesiącach (lipiec-grudzień 2025), których program wcześniej nie widział. Wynik porównałem z prostą zasadą: "tyle co w tej samej godzinie w ostatnich czterech tygodniach".

**Wynik w prostych słowach.**
- Program myli się średnio o ok. **3 rowery na godzinę** na stację, a prosta zasada o ok. 4. To około **25% dokładniej**.
- Jest lepszy od prostej zasady na **każdej z 150 stacji**, w każdym miesiącu, a najbardziej w deszczu (o niemal połowę).
- Program potrafi też podać "bezpieczną" prognozę, która w 3 przypadkach na 4 okazuje się wystarczająca. Jeśli brak rowerów jest 3 razy gorszy niż ich nadmiar,
  taki sposób planowania **obniża koszty o ok. 31%** w porównaniu z prostą zasadą.

**Co to daje operatorowi.** Lista stacji, na które warto dowieźć rowery przed daną godziną, z liczbą rowerów z zapasem bezpieczeństwa.
Demo programu pozwala wybrać stację, godzinę i pogodę oraz zobaczyć prognozę.

**Uwagi**
- Wynik dotyczy jednego miasta, 150 stacji i jednej pory roku w egzaminie (druga połowa 2025 r.). Dla zupełnie nowych stacji program nie był sprawdzany.
- Założenie "brak rowerów jest gorszy niż nadmiar".
- Program prognozuje następną godzinę, a nie kolejne dni.

