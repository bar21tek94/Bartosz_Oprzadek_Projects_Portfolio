
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Funkcja do tworzenia wykresu macierzy korelacji
def plot_correlation_matrix(corr_matrix, title):

    fig, ax = plt.subplots(figsize=(12, 10))

    # Rysowanie macierzy
    im = ax.imshow(
        corr_matrix,
        interpolation="nearest",
        aspect="auto"
    )

    # Pasek skali
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Współczynnik korelacji")

    # Ustawienie nazw kolumn i wierszy
    ax.set_xticks(np.arange(len(corr_matrix.columns)))
    ax.set_yticks(np.arange(len(corr_matrix.index)))

    ax.set_xticklabels(
        corr_matrix.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(
        corr_matrix.index
    )

    # Dodanie wartości korelacji do komórek
    for i in range(len(corr_matrix.index)):
        for j in range(len(corr_matrix.columns)):

            ax.text(
                j,
                i,
                f"{corr_matrix.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8
            )

    # Tytuł
    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout()
    plt.show()

# Detekcja outlierów metodą IQR
def detect_outliers_iqr(df, columns):
    outlier_summary = {}

    for column in columns:
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = df[
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        ]

        outlier_summary[column] = {
            "Q1": Q1,
            "Q3": Q3,
            "IQR": IQR,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": len(outliers)
        }

    return pd.DataFrame(outlier_summary).T


def show_outliers(df, columns):

    for column in columns:

        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = df[
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        ]
        if len(outliers) > 0:
            print(f"\n{'=' * 60}")
            print(f"CECHA: {column}")
            print(f"Dolna granica: {lower_bound:.2f}")
            print(f"Górna granica: {upper_bound:.2f}")
            print(f"Liczba outlierów: {len(outliers)}")
            print(f"Id klienta oraz wartość outlier:\n{outliers[['customer_id',column]]}")
            print(f"{'=' * 60}")


def plot_cp(feature, X, model, scaler):

    # Zakres wartości cechy - 5-95 percentyl
    x_min = X[feature].quantile(0.05)
    x_max = X[feature].quantile(0.95)

    x_values = np.linspace(x_min, x_max, 100)

    # Typowy klient - wartości medianowe pozostałych cech
    baseline = X.median()

    # Tworzymy 100 identycznych klientów
    X_cp = pd.DataFrame(
        [baseline] * len(x_values),
        columns=X.columns
    )

    # Zmieniamy tylko badaną cechę
    X_cp[feature] = x_values

    # Skalowanie dokładnie tak samo jak przy trenowaniu modelu
    X_cp_scaled = scaler.transform(X_cp)

    # Predykcja prawdopodobieństwa subskrypcji
    probabilities = model.predict_proba(
        X_cp_scaled
    )[:, 1]

    # Wykres
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        x_values,
        probabilities * 100,
        linewidth=2
    )

    ax.set_title(
        f"Ceteris Paribus – {feature}",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel(feature)
    ax.set_ylabel("Prawdopodobieństwo subskrypcji [%]")

    # Dopasowanie osi Y do rzeczywistego zakresu predykcji
    probability_min = probabilities.min() * 100
    probability_max = probabilities.max() * 100

    margin = (probability_max - probability_min) * 0.1

    ax.set_ylim(
        max(0, probability_min - margin),
        min(100, probability_max + margin)
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.7
    )

    plt.tight_layout()
    plt.show()