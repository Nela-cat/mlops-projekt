from mlflow import MlflowClient

MODEL_NAME = "breast_cancer"
TRACKING_URI = "http://127.0.0.1:5000"

client = MlflowClient(tracking_uri=TRACKING_URI)

# 1. Pobieramy obie wersje z rejestru
v1 = client.get_model_version(MODEL_NAME, "1")
v2 = client.get_model_version(MODEL_NAME, "2")

# 2. Odczytujemy metryki z powiazanych uruchomien (run_id)
results = []
for mv in (v1, v2):
    run = client.get_run(mv.run_id)
    acc = run.data.metrics.get("accuracy", 0.0)
    f1 = run.data.metrics.get("f1_macro", 0.0)
    algo = run.data.params.get("algorithm", "RandomForestClassifier")
    results.append((mv.version, mv.run_id, algo, acc, f1))

# 3. Czytelne porownanie
print(f"\n--- POROWNANIE WERSJI MODELU: '{MODEL_NAME}' ---")
print(f"{'Wersja':<8} {'Algorytm':<28} {'accuracy':<10} {'f1_macro':<10}")
print("-" * 58)
for ver, _, algo, acc, f1 in results:
    print(f"v{ver:<7} {algo:<28} {acc:<10.4f} {f1:<10.4f}")

# 4. Przepiecie aliasu 'champion' na wersje z wyzszym f1_macro
v1_f1 = results[0][4]
v2_f1 = results[1][4]

if v2_f1 > v1_f1:
    winner_ver, winner_f1 = v2.version, v2_f1
    note = "przepieto na wersje 2"
elif v1_f1 > v2_f1:
    winner_ver, winner_f1 = v1.version, v1_f1
    note = "pozostawiono na wersji 1"
else:
    winner_ver, winner_f1 = v1.version, v1_f1
    note = "remis (f1_macro rowne) — pozostawiono na wersji 1"

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=int(winner_ver),
)

print(
    f"\nAlias '@champion' -> wersja {winner_ver} "
    f"(f1_macro={winner_f1:.4f}; {note})."
)