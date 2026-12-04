# Sistema inteligente de distribucion - Logistica Mexicana S.A. de C.V.

Examen de la Unidad III - Fundamentos de Inteligencia Artificial (UTVT).
El programa monolitico original se dividio en modulos independientes.

## Estructura

| Archivo | Actividad | Que hace |
|---|---|---|
| `config.py` | Configuracion | Semilla, variables, carpetas y bandera `EJECUTAR_CNN` |
| `generacion_datos.py` | 1 | Genera 1,000,000 de envios y los guarda en CSV |
| `modelo_rf.py` | 2 | Random Forest: entrena, evalua y guarda el modelo |
| `modelo_kmeans.py` | 3 | K-Means: segmenta los envios en 3 grupos |
| `modelo_cnn.py` | 4 | CNN en PyTorch con MNIST |
| `verificacion.py` | 5 | Validaciones finales con `assert` |
| `main.py` | Principal | Ejecuta las actividades en orden |

## Como ejecutarlo

```
pip install -r requirements.txt
python main.py                  # completo
python main.py --sin-cnn        # sin la CNN
python main.py --envios 50000   # prueba rapida
```

## Interfaz grafica

```
python interfaz_tk.py
```

La ventana tiene un boton por actividad, un boton para ejecutar todas, una consola con los resultados, el estado de la ejecucion y un visor de las graficas.

Los archivos generados se guardan en `datos/`, `modelos/` y `resultados/`.

## Autor

Andrea Almonte Sanabria - ITIID-D-73
