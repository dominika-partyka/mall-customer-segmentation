# Segmentacja klientów galerii handlowej (K-Means, Agglomerative Clustering, DBSCAN)

Projekt z zakresu **uczenia nienadzorowanego (klasteryzacji)** zrealizowany w języku Python (`pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`) na zbiorze **Mall Customer Segmentation Data** (`200` klientów).

## Cel projektu
Podział klientów galerii handlowej na spójne segmenty na podstawie ich profilu zakupowego i demograficznego w celu wsparcia targetowania kampanii marketingowych, doboru ofert oraz planowania działań promocyjnych.

## Dane i EDA (`Mall_Customers.csv`)
- **Liczba rekordów i kolumn:** `200` wierszy, `5` kolumn (`CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`).
- **Jakość danych:** brak braków (`0` wartości pustych), brak duplikatów (`0`). W kolumnie `Annual Income (k$)` występują dwie obserwacje z wartością `137k$` (formalnie powyżej `Q3 + 1.5 * IQR = 132.75`, traktowane jako górny skraj próby, a nie błąd).
- **Zależności:** brak istotnej korelacji liniowej między `Annual Income (k$)` a `Spending Score (1-100)` (`r ≈ 0.01`) oraz umiarkowana ujemna korelacja między `Age` a `Spending Score (1-100)` (`r ≈ -0.33`).
- **Rola zmiennych:** `CustomerID` usunięto jako identyfikator; `Gender` nie wchodzi do metryki euklidesowej w głównych eksperymentach, lecz służy do opisu wyznaczonych segmentów; wszystkie cechy wejściowe standaryzowano za pomocą `StandardScaler`.

## Metody i siatka eksperymentów
Porównano **3 metody klasteryzacji** oraz prosty **baseline** (podział `2x2` względem mediany dochodu `61.5k$` i wskaźnika wydatków `50.0` w przestrzeni 2D) na **dwóch zestawach cech**:
- **Zestaw 2D:** `Annual Income (k$)`, `Spending Score (1-100)`
- **Zestaw 3D:** `Age`, `Annual Income (k$)`, `Spending Score (1-100)`

Przetestowane algorytmy:
1. **K-Means** (`k = 2..10`, metoda łokcia i *Silhouette Score*)
2. **Agglomerative Clustering** (`ward`, `average`, `complete`, `k = 2..10`, dendrogram dla `ward`)
3. **DBSCAN** (wykres *k-odległości*, siatka `min_samples` i `eps`; punkty szumu z etykietą `-1` są wyłączone z obliczania miar wewnętrznych, a ich odsetek jest raportowany osobno)

## Wyniki (osobno dla 2D i 3D)

### Przestrzeń 2D (`Annual Income` + `Spending Score`)
| Model | Klastry (bez `-1`) | Szum (`-1`) [%] | Silhouette | Davies-Bouldin | Calinski-Harabasz |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (mediany 2x2) | 4 | 0.0% | 0.332 | 1.023 | 131.0 |
| K-Means (`k=5`) | 5 | 0.0% | 0.555 | 0.572 | 248.6 |
| Agglomerative Ward (`k=5`) | 5 | 0.0% | 0.554 | 0.578 | 244.4 |
| DBSCAN (`eps=0.35`, `min_samples=5`) | 6 | 11.5% | 0.558 | 0.511 | 245.4 |

### Przestrzeń 3D (`Age` + `Annual Income` + `Spending Score`)
| Model | Klastry (bez `-1`) | Szum (`-1`) [%] | Silhouette | Davies-Bouldin | Calinski-Harabasz |
| :--- | :---: | :---: | :---: | :---: | :---: |
| K-Means (`k=6`) | 6 | 0.0% | 0.428 | 0.825 | 135.1 |
| Agglomerative Ward (`k=6`) | 6 | 0.0% | 0.420 | 0.852 | 128.0 |
| DBSCAN (`eps=0.50`, `min_samples=6`) | 5 | 33.0% | 0.528 | 0.604 | 144.4 |

> **Uwaga metodologiczna:** wartości miar dla 2D i 3D pochodzą z różnych przestrzeni cech i nie należy porównywać ich wprost jako dowodu wyższości jednego wymiaru nad drugim. Miary wewnętrzne (*Silhouette*, *Davies-Bouldin*, *Calinski-Harabasz*) faworyzują zwarte, wypukłe klastry, a w przypadku `DBSCAN` wykluczenie szumu (`-1`) dotyczy części próby.

## Profile segmentów (`K-Means 2D`, `k=5`)
- **Klaster 0 (`n=81`) – Klasyczny środek:** śr. wiek `42.7`, dochód `55.3k$`, wydatki `49.5` (`48` kobiet, `33` mężczyzn).
- **Klaster 1 (`n=39`) – Klienci VIP:** śr. wiek `32.7`, dochód `86.5k$`, wydatki `82.1` (`21` kobiet, `18` mężczyzn).
- **Klaster 2 (`n=22`) – Młodzi aktywni:** śr. wiek `25.3`, dochód `25.7k$`, wydatki `79.4` (`13` kobiet, `9` mężczyzn).
- **Klaster 3 (`n=35`) – Ostrożni zamożni:** śr. wiek `41.1`, dochód `88.2k$`, wydatki `17.1` (`19` mężczyzn, `16` kobiet).
- **Klaster 4 (`n=23`) – Oszczędni:** śr. wiek `45.2`, dochód `26.3k$`, wydatki `20.9` (`14` kobiet, `9` mężczyzn).

## Ograniczenia i kierunki dalszych prac
- Niewielka próba (`200` klientów) i brak danych transakcyjnych (np. częstotliwości wizyt czy koszyka zakupowego).
- W realnym wdrożeniu należy uwzględnić **dryf danych** oraz **dryf koncepcji** (zmiany zachowań klientów w czasie), a także wymogi **RODO** i **AI Act** (brak technik manipulacyjnych).
- Kolejne kroki: wzbogacenie danych o cechy behawioralne/RFM, testowanie innych podejść (np. *GMM* lub segmentacja zmiennych mieszanych), cykliczne monitorowanie oraz weryfikacja kampanii w testach A/B.

## Źródła definicji miar
- [Silhouette Score (`scikit-learn`)](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
- [Davies-Bouldin Index (`scikit-learn`)](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.davies_bouldin_score.html)
- [Calinski-Harabasz Index (`scikit-learn`)](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.calinski_harabasz_score.html)
