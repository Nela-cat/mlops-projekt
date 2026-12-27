import mlflow
import optuna
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split

TRACKING_URI = "http://127.0.0.1:5000"
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("lab3-optuna-nested")

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)


def objective(trial: optuna.Trial) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 400),
        "max_depth": trial.suggest_int("max_depth", 2, 16),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        "random_state": 42,
    }

    # Uruchomienie zagniezdzone (podrzedne) dla jednej proby Optuny
    with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
        mlflow.log_params(params)
        model = RandomForestClassifier(**params)
        scores = cross_val_score(
            model, X_train, y_train, cv=5, scoring="accuracy"
        )
        mean_score = float(scores.mean())
        mlflow.log_metric("cv_accuracy", mean_score)
        return mean_score


# Uruchomienie nadrzedne dla calego badania Optuny
with mlflow.start_run(run_name="optuna-study-rf"):
    study = optuna.create_study(
        study_name="lab3-optuna-nested",
        direction="maximize",
    )
    study.optimize(objective, n_trials=30)

    # Logujemy wynik koncowy do uruchomienia nadrzednego
    mlflow.log_metric("best_cv_accuracy", study.best_value)
    mlflow.log_params(study.best_params)

    print(f"\nNajlepsza wartosc (parent run): {study.best_value:.4f}")
    print(f"Najlepsze parametry (parent run): {study.best_params}")