import pandas as pd
import pytest

from data_prep import split_data


@pytest.fixture
def sample_df():
    """Przykładowy zbiór danych wykorzystywany w testach."""
    return pd.DataFrame({
        "feature_1": range(100),
        "feature_2": range(100, 200),
        "target": [0] * 50 + [1] * 50
    })


def test_split_data_respects_test_size(sample_df):
    """Sprawdza, czy podział zachowuje zadaną proporcję."""
    X_train, X_test, y_train, y_test = split_data(
        sample_df,
        test_size=0.2,
        seed=42
    )

    assert len(X_train) == 80
    assert len(X_test) == 20
    assert len(y_train) == 80
    assert len(y_test) == 20


def test_split_data_preserves_total_length(sample_df):
    """Sprawdza, czy po podziale nie giną żadne obserwacje."""
    X_train, X_test, y_train, y_test = split_data(
        sample_df,
        test_size=0.2,
        seed=42
    )

    assert len(X_train) + len(X_test) == len(sample_df)
    assert len(y_train) + len(y_test) == len(sample_df)


def test_split_data_rejects_empty_dataframe():
    """Sprawdza zachowanie dla pustego zbioru."""
    empty_df = pd.DataFrame()

    with pytest.raises(ValueError):
        split_data(empty_df)


def test_split_data_rejects_missing_target():
    """Sprawdza zachowanie przy braku kolumny target."""
    invalid_df = pd.DataFrame({
        "feature_1": [1, 2, 3]
    })

    with pytest.raises(ValueError):
        split_data(invalid_df)


def test_split_data_rejects_invalid_test_size(sample_df):
    """Sprawdza zachowanie dla niepoprawnej proporcji podziału."""
    with pytest.raises(ValueError):
        split_data(sample_df, test_size=1.5, seed=42)