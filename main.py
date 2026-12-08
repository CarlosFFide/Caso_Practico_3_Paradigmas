from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


carpeta = Path(__file__).resolve().parent
rng = np.random.default_rng(42)
cantidad = 300

area = rng.integers(50, 301, cantidad)
habitaciones = np.clip(area // 55 + rng.integers(-1, 2, cantidad), 1, 5)
banos = np.clip(habitaciones - rng.integers(0, 3, cantidad), 1, 4)
antiguedad = rng.integers(0, 41, cantidad)

precio = (
    15000000 + 420000 * area + 2500000 * habitaciones
    + 4000000 * banos - 350000 * antiguedad
    + rng.normal(0, 5000000, cantidad)
)

datos = pd.DataFrame({
    "area": area,
    "habitaciones": habitaciones,
    "banos": banos,
    "antiguedad": antiguedad,
    "precio": np.round(precio).astype(int)
})

datos.to_csv(carpeta / "viviendas.csv", index=False)

print("PREDICCIÓN DE PRECIOS DE VIVIENDAS")
print("\nDatos simulados:")
print(f"Cantidad de viviendas: {len(datos)}")
print(f"Valores faltantes: {datos.isna().sum().sum()}")
print(f"Registros duplicados: {datos.duplicated().sum()}")

X = datos[["area", "habitaciones", "banos", "antiguedad"]]
y = datos["precio"]

X_ent, X_temp, y_ent, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42
)
X_val, X_prueba, y_val, y_prueba = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

print("\nDistribución de los datos:")
print(f"Entrenamiento: {len(X_ent)}")
print(f"Validación: {len(X_val)}")
print(f"Prueba: {len(X_prueba)}")

modelo = LinearRegression()
modelo.fit(X_ent, y_ent)

pred_val = modelo.predict(X_val)
pred_prueba = modelo.predict(X_prueba)

for nombre, valores, predicciones in [
    ("Validación", y_val, pred_val),
    ("Prueba", y_prueba, pred_prueba)
]:
    mae = mean_absolute_error(valores, predicciones)
    rmse = np.sqrt(mean_squared_error(valores, predicciones))
    r2 = r2_score(valores, predicciones)

    print(f"\nResultados de {nombre.lower()}:")
    print(f"MAE:  CRC {mae:,.0f}")
    print(f"RMSE: CRC {rmse:,.0f}")
    print(f"R²:   {r2:.4f}")

print("\nEjemplos de predicciones del conjunto de prueba:")
print(f"{'Precio de referencia':>22} {'Precio estimado':>20} {'Error absoluto':>20}")
for real, estimado in zip(y_prueba.iloc[:5], pred_prueba[:5]):
    print(f"{real:22,.0f} {estimado:20,.0f} {abs(real - estimado):20,.0f}")

plt.figure(figsize=(8, 5))
plt.scatter(datos["area"], datos["precio"] / 1000000, alpha=0.65)
plt.title("Relación entre el área y el precio de venta")
plt.xlabel("Área de construcción (m²)")
plt.ylabel("Precio (millones de colones)")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(carpeta / "area_precio.png", dpi=150)
plt.close()

reales = y_prueba / 1000000
estimados = pred_prueba / 1000000
minimo = min(reales.min(), estimados.min())
maximo = max(reales.max(), estimados.max())

plt.figure(figsize=(7, 6))
plt.scatter(reales, estimados, alpha=0.75, label="Predicciones")
plt.plot([minimo, maximo], [minimo, maximo], "--", label="Predicción ideal")
plt.title("Precios de referencia y precios estimados")
plt.xlabel("Precio de referencia (millones de colones)")
plt.ylabel("Precio estimado (millones de colones)")
plt.xlim(minimo - 5, maximo + 5)
plt.ylim(minimo - 5, maximo + 5)
plt.gca().set_aspect("equal", adjustable="box")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(carpeta / "precios_estimados.png", dpi=150)
plt.close()

print("\nGráficas guardadas: area_precio.png y precios_estimados.png")
