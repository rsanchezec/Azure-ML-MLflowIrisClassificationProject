from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient
from azure.ai.ml.entities import AmlCompute, Environment
from azure.ai.ml import command
from azure.core.exceptions import ResourceNotFoundError

SUBSCRIPTION_ID = "3d06ad51-c48d-4c70-805c-7e047782eb9b"
RESOURCE_GROUP = "rsc-AzureML-RG"
WORKSPACE_NAME = "rsc-AzureML-WS"
COMPUTE_NAME = "raulec9111"

def ensure_compute(ml: MLClient, name: str):
    try:
        ml.compute.get(name)
        print(f"[OK] Compute existente: {name}")
    except ResourceNotFoundError:
        print(f"[INFO] Creando compute: {name}")
        cpu = AmlCompute(
            name=name,
            size="Standard_F2s_v2",
            min_instances=0,
            max_instances=2,
            idle_time_before_scale_down=120,
        )
        ml.compute.begin_create_or_update(cpu).result()
        print(f"[OK] Compute creado: {name}")

def main():
    cred = DefaultAzureCredential()
    ml = MLClient(cred, SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)

    ensure_compute(ml, COMPUTE_NAME)

    env = Environment(
        name="sklearn-train-env-mlflow",
        image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04:latest",
        conda_file="env/conda-train.yml",
    )

    job = command(
        command="python src/train.py",
        environment=env,
        compute=COMPUTE_NAME,
        experiment_name="iris-train-mlflow",
        description="Train RandomForest on Iris with MLflow and log model to artifacts/model/",
        code=".",
    )

    submitted = ml.jobs.create_or_update(job)
    print(f"[OK] Job enviado: {submitted.name}")
    print("[INFO] Haciendo streaming de logs hasta que finalice...")
    ml.jobs.stream(submitted.name)
    print("[OK] Job finalizado. Registra el modelo con register_model_from_job.py --job-name", submitted.name)

if __name__ == "__main__":
    main()
