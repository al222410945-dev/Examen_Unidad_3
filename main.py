"""Programa principal: Sistema inteligente de distribucion.

Uso:
    python main.py                 # corrida completa (1,000,000 de envios + CNN)
    python main.py --sin-cnn       # solo actividades 1, 2, 3 y 5
    python main.py --envios 50000  # prueba rapida con menos datos
"""
import argparse

import config
from generacion_datos import generar_datos
from modelo_rf import entrenar_random_forest
from modelo_kmeans import segmentar_envios
from verificacion import verificar


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sin-cnn", action="store_true")
    parser.add_argument("--envios", type=int, default=config.TOTAL_ENVIOS)
    args = parser.parse_args()

    ejecutar_cnn = config.EJECUTAR_CNN and not args.sin_cnn

    print("=" * 65)
    print("SISTEMA INTELIGENTE DE LOGISTICA")
    print("LOGISTICA MEXICANA S.A. DE C.V.")
    print("=" * 65)

    config.configurar(usar_torch=ejecutar_cnn)

    datos = generar_datos(args.envios)
    entrenar_random_forest(datos)
    datos, _ = segmentar_envios(datos)

    if ejecutar_cnn:
        from modelo_cnn import entrenar_cnn   # importa torch solo si se usa
        entrenar_cnn()

    verificar(datos, args.envios)
    print("\nPROYECTO FINALIZADO.")


if __name__ == "__main__":
    main()
