"""Actividad 4: aprendizaje profundo con una CNN (PyTorch, MNIST)."""
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import config


class RedCNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def entrenar_cnn(epocas=5):
    print("\n" + "=" * 65)
    print("ACTIVIDAD 4: CNN")
    print("=" * 65)

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Dispositivo:", dispositivo)
    if dispositivo.type == "cuda":
        print(torch.cuda.get_device_name(0))

    transformacion = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    ruta_mnist = os.path.join(config.DIR_DATOS, "MNIST")
    entrenamiento = datasets.MNIST(ruta_mnist, train=True, download=True,
                                   transform=transformacion)
    prueba = datasets.MNIST(ruta_mnist, train=False, download=True,
                            transform=transformacion)

    cargador_entrenamiento = DataLoader(entrenamiento, batch_size=128, shuffle=True)
    cargador_prueba = DataLoader(prueba, batch_size=256, shuffle=False)

    modelo_cnn = RedCNN().to(dispositivo)
    perdida = nn.CrossEntropyLoss()
    optimizador = optim.Adam(modelo_cnn.parameters(), lr=0.001)

    # ENTRENAMIENTO
    for epoca in range(epocas):
        modelo_cnn.train()
        perdida_total = 0
        for imagenes, etiquetas in cargador_entrenamiento:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)
            optimizador.zero_grad()
            salidas = modelo_cnn(imagenes)
            error = perdida(salidas, etiquetas)
            error.backward()
            optimizador.step()
            perdida_total += error.item()
        print(f"Epoca {epoca + 1}: "
              f"Perdida {perdida_total / len(cargador_entrenamiento):.4f}")

    # EVALUACION
    modelo_cnn.eval()
    correctos = 0
    total = 0
    with torch.no_grad():
        for imagenes, etiquetas in cargador_prueba:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)
            salidas = modelo_cnn(imagenes)
            predicciones_cnn = salidas.argmax(dim=1)
            correctos += (predicciones_cnn == etiquetas).sum().item()
            total += etiquetas.size(0)

    accuracy_cnn = correctos / total
    print("\nACCURACY CNN:", round(accuracy_cnn * 100, 2), "%")

    # PREDICCION INDIVIDUAL
    imagen, etiqueta_real = prueba[0]
    with torch.no_grad():
        entrada = imagen.unsqueeze(0).to(dispositivo)
        prediccion = modelo_cnn(entrada).argmax(dim=1).item()

    print("\nPREDICCION CNN")
    print("Numero real:", etiqueta_real)
    print("Numero reconocido:", prediccion)

    plt.figure(figsize=(5, 5))
    plt.imshow(imagen.squeeze().numpy() * 0.3081 + 0.1307, cmap="gray")
    plt.title(f"Real: {etiqueta_real} | Predicho: {prediccion}")
    plt.axis("off")
    plt.savefig(os.path.join(config.DIR_RESULTADOS, "prediccion_cnn.png"))
    plt.close()

    torch.save(modelo_cnn.state_dict(),
               os.path.join(config.DIR_MODELOS, "cnn_logistica.pth"))

    return modelo_cnn, accuracy_cnn
