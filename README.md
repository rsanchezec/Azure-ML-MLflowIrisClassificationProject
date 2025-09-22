# Azure ML + MLflow Iris Classification Project

Este proyecto demuestra un pipeline completo de MLOps utilizando Azure Machine Learning y MLflow para entrenar, registrar y desplegar un modelo de clasificación del dataset Iris.

## 🚀 Descripción del Proyecto

El proyecto implementa un clasificador Random Forest para el famoso dataset Iris, utilizando las mejores prácticas de MLOps:

- **Entrenamiento automatizado** con Azure ML Compute
- **Tracking de experimentos** con MLflow
- **Registro de modelos** como artifacts
- **Despliegue a endpoint online** para inferencia en tiempo real

## 📁 Estructura del Proyecto

```
azureml-iris-mlflow-starter/
├── env/
│   ├── conda-train.yml      # Ambiente para entrenamiento
│   └── conda-deploy.yml     # Ambiente para despliegue
├── scoring/
│   └── score.py            # Script de scoring para endpoint
├── src/
│   ├── train.py            # Script principal de entrenamiento
│   ├── submit_job.py       # Envío de job a Azure ML
│   ├── deploy.py           # Despliegue a endpoint online
│   └── register_model_from_job.py  # Registro de modelo desde job
├── requirements.txt        # Dependencias del proyecto
└── README.md              # Este archivo
```

## 🛠️ Configuración

### Prerrequisitos

- Cuenta de Azure con suscripción activa
- Azure Machine Learning Workspace configurado
- Python 3.10+
- UV package manager

### Variables de Configuración

#### Opción 1: Variables de Entorno (Recomendado)

Configura las siguientes variables de entorno:

```bash
# Windows (PowerShell)
$env:AZURE_SUBSCRIPTION_ID="tu-subscription-id"
$env:AZURE_RESOURCE_GROUP="tu-resource-group"
$env:AZURE_WORKSPACE_NAME="tu-workspace-name"
$env:AZURE_COMPUTE_NAME="tu-compute-cluster"

# Linux/macOS
export AZURE_SUBSCRIPTION_ID="tu-subscription-id"
export AZURE_RESOURCE_GROUP="tu-resource-group"
export AZURE_WORKSPACE_NAME="tu-workspace-name"
export AZURE_COMPUTE_NAME="tu-compute-cluster"
```

#### Opción 2: Archivo de Configuración

1. Copia `config.example.py` como `config.py`:
   ```bash
   copy config.example.py config.py
   ```

2. Edita `config.py` con tus valores reales:
   ```python
   SUBSCRIPTION_ID = "tu-subscription-id"
   RESOURCE_GROUP = "tu-resource-group"
   WORKSPACE_NAME = "tu-workspace-name"
   COMPUTE_NAME = "tu-compute-cluster"
   ```

⚠️ **Importante**: `config.py` está en `.gitignore` para evitar subir credenciales a GitHub.

#### Obtener tus Variables de Azure

Para encontrar tus valores:

```bash
# Listar suscripciones
az account list --output table

# Listar workspaces
az ml workspace list --output table

# Listar compute clusters
az ml compute list --output table
```

### Instalación

1. Clona el repositorio
2. Instala dependencias:
   ```bash
   uv pip install -r requirements.txt
   ```

## 🔄 Pipeline de MLOps

### 1. Entrenamiento del Modelo

El script `train.py` realiza:

- ✅ Carga del dataset Iris
- ✅ División train/test estratificada
- ✅ Entrenamiento de Random Forest (200 estimadores)
- ✅ Tracking con MLflow (métricas, parámetros)
- ✅ Guardado del modelo en `outputs/model.pkl`

**Características del modelo:**
- Algoritmo: Random Forest Classifier
- Parámetros: 200 estimadores, random_state=42
- Métrica principal: Accuracy
- Ejemplo de entrada: `[5.1, 3.5, 1.4, 0.2]` (sepal length, sepal width, petal length, petal width)

### 2. Envío a Azure ML

```bash
uv run python -m src.submit_job
```

Esto:
- Crea/verifica compute cluster Azure ML
- Configura ambiente con conda
- Envía job de entrenamiento
- Hace streaming de logs en tiempo real

### 3. Registro del Modelo

```bash
python src/register_model_from_job.py --job-name <job-name>
```

Registra el modelo desde los artifacts del job como modelo Azure ML.

### 4. Despliegue a Endpoint

```bash
python src/deploy.py --job-name <job-name>
```

Despliega el modelo a un Managed Online Endpoint con:
- ✅ Auto-scaling (0-1 instancias)
- ✅ Autenticación por clave
- ✅ Inferencia en tiempo real
- ✅ VM tipo: Standard_F2s_v2 (2 CPU cores)

## 📊 Uso del Endpoint

### Formato de Request

```json
{
  "data": [
    [5.1, 3.5, 1.4, 0.2],
    [6.3, 2.9, 5.6, 1.8]
  ]
}
```

### Ejemplo de Response

```json
{
  "predictions": [0, 2]
}
```

**Clases de salida:**
- 0: Iris Setosa
- 1: Iris Versicolor  
- 2: Iris Virginica

### Ejemplo de Consumo

```python
import requests
import json

url = "https://iris-endpoint-xxx.eastus.inference.ml.azure.com/score"
headers = {
    "Authorization": "Bearer <tu-key>",
    "Content-Type": "application/json"
}

data = {
    "data": [[5.1, 3.5, 1.4, 0.2]]
}

response = requests.post(url, headers=headers, data=json.dumps(data))
print(response.json())
```

## 🧪 MLflow Tracking

El proyecto utiliza MLflow para:

- **Métricas**: Accuracy del modelo
- **Parámetros**: n_estimators, random_state
- **Artifacts**: Modelo serializado
- **Tags**: Información del run y usuario

Puedes ver los experimentos en Azure ML Studio o ejecutar MLflow UI localmente:

```bash
mlflow ui
```

## 🏗️ Arquitectura

```mermaid
graph TD
    A[Dataset Iris] --> B[train.py]
    B --> C[Azure ML Compute]
    C --> D[MLflow Tracking]
    C --> E[Model Artifacts]
    E --> F[Model Registration]
    F --> G[Online Endpoint]
    G --> H[REST API]
```

## 🔧 Configuración de Ambientes

### Entrenamiento (`conda-train.yml`)
- Python 3.10
- scikit-learn 1.3.0
- mlflow
- azureml-mlflow

### Despliegue (`conda-deploy.yml`)  
- Python 3.10
- scikit-learn 1.3.0
- joblib
- azureml-inference-server-http

## 📈 Monitoreo y Logs

- **Logs de entrenamiento**: Disponibles en Azure ML Studio
- **Métricas del endpoint**: CPU, memoria, latencia
- **Request/Response logs**: Para debugging
- **Data drift detection**: Configurable en Azure ML

## 🚨 Troubleshooting

### Error de Cuota
Si obtienes error de cuota CPU:
```bash
python src/deploy.py --job-name <job> --instance-type Standard_B2s
```

### Error MLflow 404
El proyecto está configurado para funcionar sin endpoints MLflow externos.

### Error de Autenticación
Asegúrate de estar autenticado:
```bash
az login
```

## 🔒 Seguridad y GitHub

### Antes de Subir a GitHub

1. **Variables de entorno configuradas**: Nunca hagas commit de credenciales
2. **Archivo config.py excluido**: Está en `.gitignore`
3. **Limpiar archivos sensibles**:
   ```bash
   rm -rf mlruns/ model/ outputs/
   ```

### Variables de Entorno en CI/CD

Para GitHub Actions, configura secrets:

```yaml
# .github/workflows/deploy.yml
env:
  AZURE_SUBSCRIPTION_ID: ${{ secrets.AZURE_SUBSCRIPTION_ID }}
  AZURE_RESOURCE_GROUP: ${{ secrets.AZURE_RESOURCE_GROUP }}
  AZURE_WORKSPACE_NAME: ${{ secrets.AZURE_WORKSPACE_NAME }}
  AZURE_COMPUTE_NAME: ${{ secrets.AZURE_COMPUTE_NAME }}
```

### Archivos Excluidos del Repositorio

El `.gitignore` protege:
- 🔒 `config.py` - Configuración con credenciales
- 🔒 `mlruns/` - Datos de experimentos locales
- 🔒 `model/` - Modelos entrenados
- 🔒 `outputs/` - Artifacts temporales
- 🔒 `.venv/` - Entorno virtual

## 🤝 Contribución

1. Fork el proyecto
2. Crea una rama (`git checkout -b feature/nueva-funcionalidad`)
3. Commit cambios (`git commit -m 'Agregar nueva funcionalidad'`)
4. Push a la rama (`git push origin feature/nueva-funcionalidad`)
5. Abre un Pull Request

## 📝 Licencia

Este proyecto está bajo la Licencia MIT. Ver `LICENSE` para más detalles.

## 🏷️ Tags

`azure-ml` `mlflow` `mlops` `scikit-learn` `iris-dataset` `machine-learning` `python` `endpoint` `classification`

---

**Autor**: rsanchez  
**Versión**: 0.1  
**Última actualización**: 2025-09-22