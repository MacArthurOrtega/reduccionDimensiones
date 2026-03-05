import pandas as pd
import numpy as np


def load_data(type_dataset: str):
    """Función para cargar los datos

    Args:
        type_dataset (str): Tipo de dataset a utilizar

    Returns:
        data: Matriz de datos
        label: Matriz de etiquetas
    """
    switcher = {
        "sphere": "api/datasets/sphere_label.csv",
        "sphere_800": "api/datasets/sphere_800.csv",
        "sphere_1600": "api/datasets/sphere_1600.csv",
        "sphere_1200": "api/datasets/sphere_1200.csv",
        "iris": "api/datasets/iris.csv",
        "s_curve": "api/datasets/s_curve.csv",
        "swiss_roll": "api/datasets/swiss_roll_2.csv",
        "cube_864": "api/datasets/cube_864.csv",
        "cube_2400": "api/datasets/cube_2400.csv",
        "cube_6144": "api/datasets/cube_6144.csv",
        "anillos_X_1000": "api/datasets/anillos_X_1000.csv",
        "anillos_X_2000": "api/datasets/anillos_X_2000.csv",
        "anillos_Y_1000": "api/datasets/anillos_Y_1000.csv",
        "anillos_Y_2000": "api/datasets/anillos_Y_2000.csv",
        "anillos_Z_1000": "api/datasets/anillos_Z_1000.csv",
        "anillos_Z_2000": "api/datasets/anillos_Z_2000.csv"
    }
    data_csv = pd.read_csv(switcher[type_dataset])
    # Se extrae la columna de las etiquetas
    label = data_csv['Label'].values
    data = data_csv.drop('Label', axis=1).values
    return data, label
