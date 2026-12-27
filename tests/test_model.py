import numpy as np

from src.data import load_data, split_data
from src.evaluate import evaluate_model
from src.train import train_model


def test_load_data():
    """Test danych: wymiary, kompletnosc i liczba klas."""
    X, y = load_data()
    # Liczba obserwacji w X i y musi byc zgodna
    assert X.shape[0] == y.shape[0]
    # Zbior nie moze zawierac wartosci pustych
    assert not np.isnan(X).any()
    # Problem jest klasyfikacja binarna, oczekiwane sa dwie klasy
    assert len(np.unique(y)) == 2


def test_ksztalt_predykcji():
    """Test kontraktu: ksztalt i dziedzina predykcji."""
    X, y = load_data()
    X_train, X_test, y_train, _ = split_data(X, y)
    model = train_model(X_train, y_train)
    predykcje = model.predict(X_test)
    # Liczba predykcji musi odpowiadac liczbie obserwacji testowych
    assert predykcje.shape[0] == X_test.shape[0]
    # Predykcje moga przyjmowac wylacznie wartosci etykiet klas
    assert set(np.unique(predykcje)).issubset({0, 1})


def test_prog_trafnosci():
    """Test walidacyjny: minimalna akceptowalna jakosc modelu."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    accuracy = evaluate_model(model, X_test, y_test)
    # Model gorszy od progu oznacza regresje jakosci w projekcie
    assert accuracy > 0.90


def test_split_data():
    """Test podzialu: licznosc podzbiorow i proporcja test_size."""
    X, y = load_data()
    test_size = 0.25
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size)
    assert X_train.shape[0] == y_train.shape[0]
    assert X_test.shape[0] == y_test.shape[0]
    assert X_train.shape[0] + X_test.shape[0] == X.shape[0]
    proporcja = X_test.shape[0] / X.shape[0]
    assert abs(proporcja - test_size) < 0.01


def test_odtwarzalnosc_predykcji():
    """Test modelu: identyczne predykcje przy ustalonym ziarnie."""
    X, y = load_data()
    X_train, X_test, y_train, _ = split_data(X, y)
    model_1 = train_model(X_train, y_train)
    model_2 = train_model(X_train, y_train)
    assert np.array_equal(model_1.predict(X_test), model_2.predict(X_test))
