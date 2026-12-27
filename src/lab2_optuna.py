import optuna
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from optuna.visualization import plot_optimization_history, plot_param_importances

# Wczytanie zbioru danych i podzial identyczny jak w Cwiczeniu nr 2
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model bazowy (punkt odniesienia w tym samym skrypcie)
baseline = RandomForestClassifier(random_state=42)
baseline.fit(X_train, y_train)
baseline_test_acc = baseline.score(X_test, y_test)


def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 400),
        "max_depth": trial.suggest_int("max_depth", 2, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
    }
    model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
    score = cross_val_score(
        model, X_train, y_train, cv=5, scoring="accuracy"
    ).mean()
    return score


if __name__ == "__main__":
    # Utworzenie badania. Dokladnosc jest maksymalizowana.
    study = optuna.create_study(direction="maximize", study_name="rf_tuning")

    # Uruchomienie optymalizacji obejmujacej 50 prob
    study.optimize(objective, n_trials=50)

    print("\n--- WYNIKI OPTYMALIZACJI ---")
    print("Najlepsza wartosc funkcji celu (dokladnosc CV):", study.best_value)
    print("Najlepsza konfiguracja hiperparametrow:", study.best_params)

    # Jednokrotna ocena najlepszego modelu na zbiorze testowym
    best_model = RandomForestClassifier(
        **study.best_params, random_state=42, n_jobs=-1
    )
    best_model.fit(X_train, y_train)
    tuned_test_acc = best_model.score(X_test, y_test)

    print(
        f"Model strojony, dokladnosc na zbiorze testowym: {tuned_test_acc:.4f}"
    )
    print(
        f"Model bazowy, dokladnosc na zbiorze testowym: {baseline_test_acc:.4f}"
    )

    # Podglad dodatkowych atrybutow i metody trials_dataframe()
    print(
        f"\nNumer najlepszej proby (best_trial.number): "
        f"{study.best_trial.number}"
    )
    print(f"Laczna liczba prob (len(study.trials)): {len(study.trials)}")
    print("\nPierwsze 5 wierszy z trials_dataframe():")
    print(study.trials_dataframe().head())

    # Historia optymalizacji
    fig1 = plot_optimization_history(study)
    fig1.write_html("historia_optymalizacji.html")
    fig1.show()

    # Waznosc hiperparametrow
    fig2 = plot_param_importances(study)
    fig2.write_html("waznosc_hiperparametrow.html")
    fig2.show()