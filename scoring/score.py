import os
import joblib
import json
import numpy as np
import pandas as pd

def init():
    """
    Esta función se llama al inicializar o iniciar el contenedor, generalmente después de crear o actualizar la implementación.
    Puede escribir la lógica aquí para realizar operaciones de inicialización, como almacenar el modelo en caché.
    """
    global model
    # AZUREML_MODEL_DIR es una variable de entorno creada durante la implementación.
    # Es la ruta a la carpeta (descargada del almacén de datos) que contiene todos los artefactos del modelo registrado
    model_path = os.path.join(os.getenv("AZUREML_MODEL_DIR"), "model.pkl")
    # Deserialize the model file back into a sklearn model
    model = joblib.load(model_path)
    print("Model loaded successfully")

def run(raw_data):
    """
    Esta función se llama cada vez que se invoca el punto final para realizar la puntuación/predicción.
    En el ejemplo, extraemos los datos de la entrada JSON, llamamos al método predict() del modelo scikit-learn y devolvemos el resultado.
    """
    try:
        # Parse input data
        data = json.loads(raw_data)["data"]
        data = np.array(data)
        
        # Make prediction
        result = model.predict(data)
        
        # Return prediction as JSON
        return {"predictions": result.tolist()}
    except Exception as e:
        error = str(e)
        return {"error": error}