import os
import joblib
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

from data_prep import (
    DATA_PATH,
    TEST_SIZE,
    RANDOM_SEED,
    load_data,
    split_data
)

# Wczytanie konfiguracji
load_dotenv()


def get_required_env(name):
    value = os.getenv(name)

    if value is None or value.strip() == "":
        raise ValueError(f"Brak wymaganej zmiennej środowiskowej: {name}")

    return value


MODEL_PATH = get_required_env("MODEL_PATH")
RESULTS_PATH = get_required_env("RESULTS_PATH")


def evaluate_model():
    """Ocenia zapisany wcześniej model bez ponownego trenowania."""

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Nie znaleziono modelu: {MODEL_PATH}. Najpierw uruchom train.py."
        )

    # Wczytanie wytrenowanego modelu
    model = joblib.load(MODEL_PATH)

    # Przygotowanie tych samych danych testowych
    df = load_data(DATA_PATH)

    X_train, X_test, y_train, y_test = split_data(
        df,
        test_size=TEST_SIZE,
        seed=RANDOM_SEED
    )

    # Predykcja i obliczenie metryk
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    results = f"""
Wyniki ewaluacji modelu
=======================

Accuracy: {accuracy:.4f}

Classification report:
{report}
"""

    # Zapisanie wyników do pliku
    os.makedirs(os.path.dirname(RESULTS_PATH) or ".", exist_ok=True)

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        file.write(results)

    print(results)
    print(f"Wyniki zapisano w pliku: {RESULTS_PATH}")

    return accuracy


if __name__ == "__main__":
    evaluate_model()