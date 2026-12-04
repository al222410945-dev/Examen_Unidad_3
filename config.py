"""Configuracion general del proyecto (Bloque 1 del programa monolitico)."""
import os
import numpy as np

SEMILLA = 42
TOTAL_ENVIOS = 1_000_000

# False permite trabajar primero solo con las actividades 1, 2 y 3.
EJECUTAR_CNN = True

VARIABLES = [
    "distancia_km",
    "peso_kg",
    "trafico",
    "preparacion_horas",
    "paquetes",
]

BASE = os.path.dirname(os.path.abspath(__file__))
DIR_DATOS = os.path.join(BASE, "datos")
DIR_MODELOS = os.path.join(BASE, "modelos")
DIR_RESULTADOS = os.path.join(BASE, "resultados")


def configurar(usar_torch=False):
    """Fija las semillas y crea las carpetas de trabajo."""
    np.random.seed(SEMILLA)
    if usar_torch:
        import torch
        torch.manual_seed(SEMILLA)
    for carpeta in (DIR_DATOS, DIR_MODELOS, DIR_RESULTADOS):
        os.makedirs(carpeta, exist_ok=True)
