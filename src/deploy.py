import argparse, datetime
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient
from azure.ai.ml.entities import ManagedOnlineEndpoint, ManagedOnlineDeployment, Model, Environment, CodeConfiguration

SUBSCRIPTION_ID = "3d06ad51-c48d-4c70-805c-7e047782eb9b"
RESOURCE_GROUP = "rsc-AzureML-RG"
WORKSPACE_NAME = "rsc-AzureML-WS"

def main():
    parser = argparse.ArgumentParser(description="Despliega un modelo desde job artifacts a Managed Online Endpoint.")
    parser.add_argument("--job-name", required=True, help="Nombre del job que contiene el modelo como artifact")
    parser.add_argument("--instance-type", default="Standard_F2s_v2")
    parser.add_argument("--auth-mode", default="key", choices=["key","aad"])
    args = parser.parse_args()

    cred = DefaultAzureCredential()
    ml = MLClient(cred, SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)

    # Crear modelo desde job artifacts
    ts = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    model_name = f"iris-model-{ts}"
    
    model = Model(
        name=model_name,
        path=f"azureml://jobs/{args.job_name}/outputs/artifacts/paths/outputs/model.pkl",
        description="Iris RandomForest model from job artifacts"
    )
    ml.models.create_or_update(model)
    
    endpoint_name = f"iris-endpoint-{ts}"
    print(f"[INFO] Creando endpoint: {endpoint_name}")

    endpoint = ManagedOnlineEndpoint(
        name=endpoint_name,
        auth_mode=args.auth_mode,
        description="Endpoint online para RandomForest Iris",
    )
    ml.begin_create_or_update(endpoint).result()

    # Crear environment para sklearn
    env = Environment(
        name=f"sklearn-env-{ts}",
        image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04:latest",
        conda_file="env/conda-deploy.yml"
    )

    deployment = ManagedOnlineDeployment(
        name="blue",
        endpoint_name=endpoint_name,
        model=f"azureml:{model_name}:1",
        environment=env,
        code_configuration=CodeConfiguration(
            code="./scoring",
            scoring_script="score.py"
        ),
        instance_type=args.instance_type,
        instance_count=1,
    )
    ml.begin_create_or_update(deployment).result()

    ep = ml.online_endpoints.get(endpoint_name)
    ep.traffic = {"blue": 100}
    ml.begin_create_or_update(ep).result()
    print(f"[INFO] Endpoint: {endpoint_name}")
    if args.auth_mode == "key":
        keys = ml.online_endpoints.list_keys(name=endpoint_name)
        print(f"[INFO] Primary key: {keys.primary_key}")
    print(f"[INFO] Scoring URL: {ep.scoring_uri}")

if __name__ == "__main__":
    main()
