"""Actividad 2: aprendizaje supervisado con Random Forest."""
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

import config


def entrenar_random_forest(datos):
    print("\n" + "=" * 65)
    print("ACTIVIDAD 2: RANDOM FOREST")
    print("=" * 65)

    X = datos[config.VARIABLES]
    y = datos["retraso"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print("Entrenamiento:", len(X_train))
    print("Prueba:", len(X_test))

    modelo_rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    print("\nENTRENANDO MODELO...")
    modelo_rf.fit(X_train, y_train)

    predicciones = modelo_rf.predict(X_test)

    metricas = {
        "accuracy": accuracy_score(y_test, predicciones),
        "precision": precision_score(y_test, predicciones, zero_division=0),
        "recall": recall_score(y_test, predicciones, zero_division=0),
        "f1": f1_score(y_test, predicciones, zero_division=0),
    }

    print("\nRESULTADOS RANDOM FOREST")
    print("Accuracy:", metricas["accuracy"])
    print("Precision:", metricas["precision"])
    print("Recall:", metricas["recall"])
    print("F1-score:", metricas["f1"])

    print("\nREPORTE:")
    print(classification_report(y_test, predicciones, zero_division=0))

    matriz = confusion_matrix(y_test, predicciones, labels=[0, 1])
    print("\nMATRIZ DE CONFUSION:")
    print(matriz)

    plt.figure(figsize=(7, 5))
    plt.imshow(matriz, cmap="Blues")
    plt.title("Matriz de confusion")
    plt.xlabel("Prediccion")
    plt.ylabel("Valor real")
    plt.xticks([0, 1], ["A tiempo", "Retrasado"])
    plt.yticks([0, 1], ["A tiempo", "Retrasado"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, matriz[i, j], ha="center", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(config.DIR_RESULTADOS, "matriz_confusion.png"))
    plt.close()

    importancias = pd.DataFrame({
        "variable": config.VARIABLES,
        "importancia": modelo_rf.feature_importances_,
    }).sort_values("importancia", ascending=False)

    print("\nIMPORTANCIA DE VARIABLES:")
    print(importancias)

    importancias.to_csv(
        os.path.join(config.DIR_RESULTADOS, "importancia_variables.csv"), index=False
    )
    joblib.dump(modelo_rf, os.path.join(config.DIR_MODELOS, "random_forest.joblib"))

    return modelo_rf, metricas
