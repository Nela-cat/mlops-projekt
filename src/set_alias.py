from mlflow import MlflowClient

client = MlflowClient(tracking_uri="http://127.0.0.1:5000")
client.set_registered_model_alias(
    name="breast_cancer",
    alias="champion",
    version=1,
)

print("Ustawiono alias '@champion' na wersje 1 modelu 'breast_cancer'.")
