import os
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

# Wczytanie konfiguracji z pliku .env
load_dotenv()


def get_required_env(name):
    value = os.getenv(name)

    if value is None or value.strip() == "":
        raise ValueError(f"Brak wymaganej zmiennej środowiskowej: {name}")

    return value


# Parametry pobierane z .env
DATA_PATH = get_required_env("DATA_PATH")
TEST_SIZE = float(get_required_env("TEST_SIZE"))
RANDOM_SEED = int(get_required_env("RANDOM_SEED"))


def load_data(path=DATA_PATH):
    """Wczytuje dane z pliku CSV i zwraca DataFrame."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Nie znaleziono pliku: {path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Zbiór danych jest pusty.")

    return df


def split_data(df, test_size=TEST_SIZE, seed=RANDOM_SEED):
    """Dzieli dane na zbiory treningowy i testowy."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Nie można dzielić pustego lub niepoprawnego zbioru danych.")

    if "target" not in df.columns:
        raise ValueError("Brak kolumny target w zbiorze danych.")

    if not 0 < test_size < 1:
        raise ValueError("test_size musi być pomiędzy 0 a 1.")

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y
    )

    return X_train, X_test, y_train, y_test