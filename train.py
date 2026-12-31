import os

import joblib
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import DATA_PATH, RANDOM_SEED, TEST_SIZE, load_data, split_data

# Wczytanie konfiguracji
load_dotenv()


def get_required_env(name):
    value = os.getenv(name)

    if value is None or value.strip() == "":
        raise ValueError(f"Brak wymaganej zmiennej środowiskowej: {name}")

    return value


# Hiperparametry modelu pobierane z .env
MODEL_TYPE = get_required_env("MODEL_TYPE")
MODEL_MAX_ITER = int(get_required_env("MODEL_MAX_ITER"))
MODEL_C = float(get_required_env("MODEL_C"))
MODEL_SOLVER = get_required_env("MODEL_SOLVER")
MODEL_PATH = get_required_env("MODEL_PATH")


def train_model():
    """Trenuje model i zapisuje go na dysku."""

    if MODEL_TYPE != "logistic_regression":
        raise ValueError(f"Nieobsługiwany typ modelu: {MODEL_TYPE}")

    df = load_data(DATA_PATH)

    X_train, X_test, y_train, _y_test = split_data(
        df, test_size=TEST_SIZE, seed=RANDOM_SEED
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=MODEL_MAX_ITER,
                    C=MODEL_C,
                    solver=MODEL_SOLVER,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    # Utworzenie katalogu na model, jeśli jeszcze nie istnieje
    os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("Model został wytrenowany i zapisany.")
    print(f"Ścieżka modelu: {MODEL_PATH}")
    print(f"Rozmiar danych treningowych: {X_train.shape}")
    print(f"Rozmiar danych testowych: {X_test.shape}")

    return model


if __name__ == "__main__":
    train_model()
