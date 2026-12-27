import optuna
from optuna.visualization import plot_optimization_history, plot_param_importances
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split

# Wczytanie zbioru danych i identyczny podzial train/test (80% / 20%)
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model bazowy (punkt odniesienia z domyslnymi hiperparametrami)
baseline = RandomForestClassifier(random_state=42)
baseline_cv = cross_val_score(
    baseline, X_train, y_train, cv=5, scoring="accuracy"
)
baseline.fit(X_train, y_train)
baseline_test_acc = baseline.score(X_test, y_test)


def objective(trial):
    # Rozszerzona przestrzen przeszukiwania (3 stare + 4 nowe hiperparametry)
    params = {
        # Hiperparametry z punktu 3.2:
        "n_estimators": trial.suggest_int("n_estimators", 50, 400),
        "max_depth": trial.suggest_int("max_depth", 2, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        # Nowe hiperparametry (Cwiczenie nr 1):
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical(
            "max_features", ["sqrt", "log2", None]
        ),
        "criterion": trial.suggest_categorical(
            "criterion", ["gini", "entropy"]
        ),
        "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
    }

    model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
    score = cross_val_score(
        model, X_train, y_train, cv=5, scoring="accuracy"
    ).mean()
    return score


if __name__ == "__main__":
    study = optuna.create_study(direction="maximize", study_name="rf_extended")
    study.optimize(objective, n_trials=50)

    print("\n--- POROWNANIE: BASELINE VS PRZESTRZEN ROZSZERZONA ---")
    print(
        f"Baseline, dokladnosc CV: {baseline_cv.mean():.4f} "
        f"(odch. std. {baseline_cv.std():.4f})"
    )
    print(f"Baseline, dokladnosc testowa: {baseline_test_acc:.4f}")
    print(
        f"\nNajlepsza proba (best_trial.number): {study.best_trial.number}"
    )
    print(f"Model strojony (7 hiperparam.), dokladnosc CV: {study.best_value:.4f}")
    print(f"Najlepsze hiperparametry: {study.best_params}")

    # Jednokrotna ocena najlepszego modelu na zbiorze testowym
    best_model = RandomForestClassifier(
        **study.best_params, random_state=42, n_jobs=-1
    )
    best_model.fit(X_train, y_train)
    tuned_test_acc = best_model.score(X_test, y_test)
    print(f"Model strojony (7 hiperparam.), dokladnosc testowa: {tuned_test_acc:.4f}")

    # Wizualizacje (zapis do HTML + otwarcie w przegladarce)
    fig1 = plot_optimization_history(study)
    fig1.write_html("zad1_historia.html")
    fig1.show()

    fig2 = plot_param_importances(study)
    fig2.write_html("zad1_waznosc.html")
    fig2.show()