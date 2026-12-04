"""Actividad 5: verificacion general."""


def verificar(datos, total_esperado):
    print("\n" + "=" * 65)
    print("VERIFICACION GENERAL")
    print("=" * 65)

    print("Total de registros:", len(datos))
    print("Columnas:", list(datos.columns))
    print("Valores nulos:", datos.isnull().sum().sum())
    print("Cantidad de clusters:", datos["cluster"].nunique())

    assert len(datos) == total_esperado
    assert datos.isnull().sum().sum() == 0
    assert datos["cluster"].nunique() == 3
    assert datos["retraso"].isin([0, 1]).all()

    print("\nTODAS LAS VALIDACIONES FUERON CORRECTAS.")
