"""Actividad 3: aprendizaje no supervisado con K-Means."""
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

import config


def segmentar_envios(datos):
    print("\n" + "=" * 65)
    print("ACTIVIDAD 3: K-MEANS")
    print("=" * 65)

    X_kmeans = datos[config.VARIABLES]

    escalador = StandardScaler()
    X_escalado = escalador.fit_transform(X_kmeans)

    modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    datos["cluster"] = modelo_kmeans.fit_predict(X_escalado)

    print("\nCANTIDAD POR CLUSTER:")
    print(datos["cluster"].value_counts().sort_index())

    perfil = datos.groupby("cluster")[config.VARIABLES + ["retraso"]].mean()
    perfil["porcentaje_retrasos"] = datos.groupby("cluster")["retraso"].mean() * 100

    print("\nPERFILES DE CLUSTERS:")
    print(perfil)
    perfil.to_csv(os.path.join(config.DIR_RESULTADOS, "perfil_clusters.csv"))

    muestra = datos.sample(15000, random_state=42)
    plt.figure(figsize=(9, 6))
    plt.scatter(muestra["distancia_km"], muestra["peso_kg"],
                c=muestra["cluster"], alpha=0.5)
    plt.xlabel("Distancia km")
    plt.ylabel("Peso kg")
    plt.title("Segmentacion de envios")
    plt.savefig(os.path.join(config.DIR_RESULTADOS, "segmentacion_kmeans.png"))
    plt.close()

    joblib.dump(modelo_kmeans, os.path.join(config.DIR_MODELOS, "kmeans.joblib"))
    joblib.dump(escalador, os.path.join(config.DIR_MODELOS, "escalador.joblib"))
    datos.to_csv(
        os.path.join(config.DIR_RESULTADOS, "envios_segmentados.csv"), index=False
    )

    return datos, perfil
