import optuna
from optuna.trial import TrialState
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Wczytanie zbioru danych i taki sam podzial train/test (80/20)
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Wydzielenie zbioru walidacyjnego z czesci treningowej (75/25 z 455 -> 341 i 114)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
)


def objective_pruning(trial):
    params = {
        # Celowo duza, stala liczba etapow. O momencie przerwania decyduje pruner.
        "n_estimators": 300,
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
    }
    model = GradientBoostingClassifier(**params, random_state=42)
    model.fit(X_tr, y_tr)

    # Ocena modelu etapami, po kolejnych drzewach
    for step, y_pred in enumerate(model.staged_predict(X_val)):
        acc = accuracy_score(y_val, y_pred)

        # Raportowanie wyniku posredniego
        trial.report(acc, step)

        # Sprawdzenie decyzji prunera i ewentualne przerwanie proby
        if trial.should_prune():
            raise optuna.TrialPruned()

    return acc


if __name__ == "__main__":
    study_pruned = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,  # pierwsze piec prob nigdy nie jest przycinanych
            n_warmup_steps=20,
            # zadna proba nie jest przycinana przed dwudziestym krokiem
        ),
    )
    study_pruned.optimize(objective_pruning, n_trials=40)

    # Zestawienie liczby prob ukonczonych i przycietych
    pruned = [t for t in study_pruned.trials if t.state == TrialState.PRUNED]
    complete = [t for t in study_pruned.trials if t.state == TrialState.COMPLETE]

    print("\n--- WYNIKI PRUNINGU ---")
    print(f"Proby ukonczone: {len(complete)}, proby przyciete: {len(pruned)}")
    print(f"Najlepsza dokladnosc walidacyjna: {study_pruned.best_value:.4f}")
    print(f"Najlepsze hiperparametry: {study_pruned.best_params}")
