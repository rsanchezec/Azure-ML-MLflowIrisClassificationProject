import argparse
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model

SUBSCRIPTION_ID = "3d06ad51-c48d-4c70-805c-7e047782eb9b"
RESOURCE_GROUP = "rsc-AzureML-RG"
WORKSPACE_NAME = "rsc-AzureML-WS"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-name", required=True, help="Nombre del job que contiene el artifact MLflow en 'model/'")
    parser.add_argument("--model-name", default="iris-mlflow-model", help="Nombre del modelo a registrar")
    args = parser.parse_args()

    cred = DefaultAzureCredential()
    ml = MLClient(cred, SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)

    model_path = f"azureml://jobs/{args.job_name}/outputs/artifacts/paths/outputs/model.pkl"

    model = Model(
        name=args.model_name,
        path=model_path,
        type="custom_model",
        description="RandomForest (scikit-learn) entrenado en Iris",
        tags={"framework": "scikit-learn", "format": "pickle", "dataset": "iris"},
    )

    created = ml.models.create_or_update(model)
    print(f"[OK] Modelo registrado: {created.name} v{created.version}")
    print(f"[INFO] Path: {model_path}")

if __name__ == "__main__":
    main()
