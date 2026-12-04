"""Interfaz grafica (Tkinter) del sistema inteligente de distribucion.

Permite ejecutar cada actividad con un boton, ver los resultados en una
consola dentro de la ventana y abrir las graficas generadas.

Uso:
    python interfaz_tk.py
"""
import matplotlib
matplotlib.use("Agg")   # las graficas se guardan en archivo, no abren ventanas

import os
import queue
import threading
import traceback
import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.scrolledtext import ScrolledText
from contextlib import redirect_stdout, redirect_stderr

import config
from generacion_datos import generar_datos
from modelo_rf import entrenar_random_forest
from modelo_kmeans import segmentar_envios
from verificacion import verificar

# Colores de la interfaz
AZUL_OSCURO = "#1B3A5F"
AZUL = "#2C5282"
VERDE = "#2F855A"
GRIS = "#718096"
FONDO = "#F0F2F5"
CONSOLA_FONDO = "#1A202C"
CONSOLA_TEXTO = "#E2E8F0"
COLOR_ESPERA = "#4A5568"
COLOR_EJECUTANDO = "#2B6CB0"
COLOR_OK = "#2F855A"
COLOR_ERROR = "#C53030"

MINIMO_ENVIOS = 20000   # K-Means grafica una muestra de 15,000 envios


class EscritorCola:
    """Recibe lo que el programa imprime y lo manda a la ventana."""

    encoding = "utf-8"

    def __init__(self, cola, ignorar_progreso=False):
        self.cola = cola
        self.ignorar_progreso = ignorar_progreso

    def write(self, texto):
        # Las barras de descarga usan "\r"; se omiten para no llenar la consola.
        if self.ignorar_progreso and "\r" in texto:
            return len(texto)
        if texto:
            self.cola.put(("texto", texto))
        return len(texto)

    def flush(self):
        pass

    def isatty(self):
        return False


class Interfaz(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("LOGISTICA MEXICANA S.A. DE C.V. - Sistema Inteligente de Distribucion")
        self.geometry("1000x740")
        self.minsize(860, 600)
        self.configure(bg=FONDO)

        self.cola = queue.Queue()
        self.ocupado = False
        self.datos = None          # tabla de envios compartida entre actividades
        self.total_datos = 0       # cuantos envios se generaron
        self.total_pedido = config.TOTAL_ENVIOS
        self.botones = []
        self.fotos = []

        self.crear_widgets()
        self.after(100, self.vaciar_cola)

    # --------------------------------------------------------
    # CONSTRUCCION DE LA VENTANA
    # --------------------------------------------------------
    def crear_boton(self, padre, texto, comando, color):
        boton = tk.Button(
            padre, text=texto, command=comando,
            bg=color, fg="white",
            activebackground=color, activeforeground="white",
            disabledforeground="#CBD5E0",
            relief="flat", bd=0, cursor="hand2",
            font=("Segoe UI", 10, "bold"), pady=9,
        )
        self.botones.append(boton)
        return boton

    def crear_widgets(self):
        # Encabezado
        encabezado = tk.Frame(self, bg=AZUL_OSCURO)
        encabezado.pack(fill="x")
        tk.Label(encabezado, text="LOGISTICA MEXICANA S.A. DE C.V.",
                 bg=AZUL_OSCURO, fg="white",
                 font=("Segoe UI", 16, "bold")).pack(pady=(10, 0))
        tk.Label(encabezado, text="Sistema inteligente de distribucion",
                 bg=AZUL_OSCURO, fg="#BEE3F8",
                 font=("Segoe UI", 10)).pack(pady=(0, 10))

        # Botones de las actividades 1 a 5
        self.actividades = [
            (1, "Generacion de Datos", self.act1),
            (2, "Random Forest", self.act2),
            (3, "K-Means", self.act3),
            (4, "CNN", self.act4),
            (5, "Verificacion", self.act5),
        ]
        fila1 = tk.Frame(self, bg=FONDO)
        fila1.pack(fill="x", padx=12, pady=(12, 6))
        for i, (num, nombre, funcion) in enumerate(self.actividades):
            fila1.columnconfigure(i, weight=1)
            boton = self.crear_boton(
                fila1, f"{num}. {nombre}",
                lambda t=[(num, nombre, funcion)]: self.ejecutar(t), AZUL)
            boton.grid(row=0, column=i, sticky="ew", padx=4)

        # Ejecutar todas, graficas y limpiar
        fila2 = tk.Frame(self, bg=FONDO)
        fila2.pack(fill="x", padx=12, pady=6)
        fila2.columnconfigure(0, weight=3)
        fila2.columnconfigure(1, weight=1)
        fila2.columnconfigure(2, weight=1)
        fila2.columnconfigure(3, weight=1)
        self.crear_boton(fila2, "EJECUTAR TODAS LAS ACTIVIDADES (1 A 5)",
                         lambda: self.ejecutar(self.actividades),
                         VERDE).grid(row=0, column=0, sticky="ew", padx=4)
        self.crear_boton(fila2, "Ver graficas", self.ver_graficas,
                         AZUL).grid(row=0, column=1, sticky="ew", padx=4)
        self.crear_boton(fila2, "Abrir resultados", self.abrir_resultados,
                         AZUL).grid(row=0, column=2, sticky="ew", padx=4)
        # Limpiar no se bloquea mientras corre una actividad
        tk.Button(fila2, text="Limpiar consola", command=self.limpiar,
                  bg=GRIS, fg="white", activebackground=GRIS,
                  activeforeground="white", relief="flat", bd=0,
                  cursor="hand2", font=("Segoe UI", 10, "bold"),
                  pady=9).grid(row=0, column=3, sticky="ew", padx=4)

        # Cantidad de envios
        fila3 = tk.Frame(self, bg=FONDO)
        fila3.pack(fill="x", padx=16, pady=(4, 0))
        tk.Label(fila3, text="Cantidad de envios a generar:", bg=FONDO,
                 font=("Segoe UI", 9)).pack(side="left")
        self.total_var = tk.StringVar(value=f"{config.TOTAL_ENVIOS:,}")
        self.entrada_total = tk.Entry(fila3, textvariable=self.total_var,
                                      width=12, justify="right")
        self.entrada_total.pack(side="left", padx=6)
        tk.Label(fila3, text=f"(minimo {MINIMO_ENVIOS:,}; menos datos = prueba mas rapida)",
                 bg=FONDO, fg=GRIS, font=("Segoe UI", 8)).pack(side="left")

        # Estado y barra de progreso
        fila4 = tk.Frame(self, bg=FONDO)
        fila4.pack(fill="x", padx=16, pady=(8, 4))
        self.estado = tk.Label(fila4, text="Estado: en espera.", bg=FONDO,
                               fg=COLOR_ESPERA, font=("Segoe UI", 10, "bold"),
                               anchor="w")
        self.estado.pack(side="left", fill="x", expand=True)
        self.progreso = ttk.Progressbar(fila4, mode="indeterminate", length=180)
        self.progreso.pack(side="right")

        # Consola de resultados
        self.consola = ScrolledText(
            self, bg=CONSOLA_FONDO, fg=CONSOLA_TEXTO,
            insertbackground=CONSOLA_TEXTO, font=("Consolas", 10),
            relief="flat", state="disabled", wrap="none")
        self.consola.pack(fill="both", expand=True, padx=12, pady=(0, 12))

    # --------------------------------------------------------
    # CONSOLA Y ESTADO
    # --------------------------------------------------------
    def escribir(self, texto):
        self.consola.config(state="normal")
        self.consola.insert(tk.END, texto)
        self.consola.see(tk.END)
        self.consola.config(state="disabled")

    def limpiar(self):
        self.consola.config(state="normal")
        self.consola.delete("1.0", tk.END)
        self.consola.config(state="disabled")

    def vaciar_cola(self):
        """Pasa a la ventana lo que mandaron los hilos de trabajo."""
        try:
            while True:
                item = self.cola.get_nowait()
                tipo = item[0]
                if tipo == "texto":
                    self.escribir(item[1])
                elif tipo == "estado":
                    self.estado.config(text="Estado: " + item[1], fg=item[2])
                elif tipo == "error":
                    messagebox.showerror("Error", item[1])
                elif tipo == "libre":
                    self.liberar(item[1], item[2])
        except queue.Empty:
            pass
        self.after(100, self.vaciar_cola)

    def bloquear(self, bloqueado):
        estado = "disabled" if bloqueado else "normal"
        for boton in self.botones:
            boton.config(state=estado)
        self.entrada_total.config(state=estado)

    def liberar(self, ok, fueron_todas):
        self.progreso.stop()
        self.bloquear(False)
        self.ocupado = False
        if ok and fueron_todas:
            messagebox.showinfo("Proyecto finalizado",
                                "Las cinco actividades se ejecutaron correctamente.")

    # --------------------------------------------------------
    # EJECUCION EN UN HILO (la ventana no se congela)
    # --------------------------------------------------------
    def ejecutar(self, tareas):
        if self.ocupado:
            return
        try:
            total = int(self.total_var.get().replace(",", "").strip())
        except ValueError:
            messagebox.showwarning("Dato no valido",
                                   "Escribe un numero entero de envios.")
            return
        if total < MINIMO_ENVIOS:
            messagebox.showwarning("Dato no valido",
                                   f"La cantidad minima es {MINIMO_ENVIOS:,} envios.")
            return

        self.total_pedido = total
        self.ocupado = True
        self.bloquear(True)
        self.progreso.start(12)
        hilo = threading.Thread(target=self.trabajo, args=(tareas,), daemon=True)
        hilo.start()

    def trabajo(self, tareas):
        ok = True
        actual = ""
        try:
            with redirect_stdout(EscritorCola(self.cola)), \
                 redirect_stderr(EscritorCola(self.cola, True)):
                for num, nombre, funcion in tareas:
                    actual = f"{num} - {nombre}"
                    self.cola.put(("estado",
                                   f"ejecutando actividad {actual}...",
                                   COLOR_EJECUTANDO))
                    funcion()
                    self.cola.put(("estado",
                                   f"Actividad {actual} finalizada.",
                                   COLOR_OK))
                if len(tareas) > 1:
                    print("\nPROYECTO FINALIZADO.")
        except Exception as error:
            ok = False
            self.cola.put(("texto", "\n" + traceback.format_exc()))
            self.cola.put(("estado", f"error en la actividad {actual}.", COLOR_ERROR))
            self.cola.put(("error", f"Actividad {actual}:\n{error}"))
        finally:
            self.cola.put(("libre", ok, len(tareas) > 1))

    # --------------------------------------------------------
    # LAS CINCO ACTIVIDADES (llaman a los modulos del proyecto)
    # --------------------------------------------------------
    def act1(self):
        config.configurar()
        self.datos = generar_datos(self.total_pedido)
        self.total_datos = len(self.datos)

    def asegurar_datos(self):
        if self.datos is None:
            print("(Primero se generan los datos de la actividad 1)")
            self.act1()

    def act2(self):
        self.asegurar_datos()
        entrenar_random_forest(self.datos)

    def act3(self):
        self.asegurar_datos()
        self.datos, _ = segmentar_envios(self.datos)

    def act4(self):
        config.configurar(usar_torch=True)
        print("(La primera vez se descarga MNIST; puede tardar unos minutos.)")
        from modelo_cnn import entrenar_cnn   # importa torch solo aqui
        entrenar_cnn()

    def act5(self):
        self.asegurar_datos()
        if "cluster" not in self.datos.columns:
            print("(Primero se ejecuta K-Means para crear los clusters)")
            self.act3()
        verificar(self.datos, self.total_datos)

    # --------------------------------------------------------
    # GRAFICAS Y CARPETA DE RESULTADOS
    # --------------------------------------------------------
    def ver_graficas(self):
        archivos = [
            ("Matriz de confusion", "matriz_confusion.png"),
            ("Segmentacion K-Means", "segmentacion_kmeans.png"),
            ("Prediccion CNN", "prediccion_cnn.png"),
        ]
        existentes = []
        for titulo, nombre in archivos:
            ruta = os.path.join(config.DIR_RESULTADOS, nombre)
            if os.path.exists(ruta):
                existentes.append((titulo, ruta))

        if not existentes:
            messagebox.showinfo(
                "Graficas",
                "Todavia no hay graficas.\nEjecuta primero las actividades 2, 3 y 4.")
            return

        from PIL import Image, ImageTk
        ventana = tk.Toplevel(self)
        ventana.title("Graficas generadas")
        cuaderno = ttk.Notebook(ventana)
        cuaderno.pack(fill="both", expand=True)
        self.fotos = []
        for titulo, ruta in existentes:
            imagen = Image.open(ruta)
            imagen.thumbnail((820, 560))
            foto = ImageTk.PhotoImage(imagen)
            self.fotos.append(foto)   # evita que Python borre la imagen
            marco = ttk.Frame(cuaderno)
            tk.Label(marco, image=foto).pack(padx=10, pady=10)
            cuaderno.add(marco, text=titulo)

    def abrir_resultados(self):
        if hasattr(os, "startfile"):
            os.makedirs(config.DIR_RESULTADOS, exist_ok=True)
            os.startfile(config.DIR_RESULTADOS)
        else:
            messagebox.showinfo("Resultados", config.DIR_RESULTADOS)


if __name__ == "__main__":
    Interfaz().mainloop()
