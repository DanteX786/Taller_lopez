# ============================================================
# Ejercicio 2. Predicción del costo de mantenimiento de un vehículo
# ============================================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Identificar las variables
#    X (independiente): kilómetros recorridos (miles de km)
#    Y (dependiente):   costo de mantenimiento (miles de COP)
print("VARIABLES")
print("X (independiente): kilómetros recorridos (miles)")
print("Y (dependiente):   costo de mantenimiento (miles de COP)")

# 1. Crear el DataFrame
datos = {
    "kilometros": [10, 20, 30, 40, 50, 60, 70, 80],
    "costo": [150, 190, 220, 270, 300, 340, 380, 420]
}
df = pd.DataFrame(datos)
print("\nDATOS HISTÓRICOS")
print(df)

X = df[["kilometros"]]
y = df["costo"]

# 3. Entrenar el modelo
modelo = LinearRegression()
modelo.fit(X, y)

# 4. Ecuación de la recta
m = modelo.coef_[0]
b = modelo.intercept_
print("\nRESULTADOS DEL ENTRENAMIENTO")
print(f"Pendiente (m):  {m:.4f}")
print(f"Intercepto (b): {b:.4f}")
print(f"Ecuación: Ŷ = {b:.2f} + {m:.2f}X")

# 5. Coeficiente R²
r2 = r2_score(y, modelo.predict(X))
print(f"\nR²: {r2:.4f}")

# 6. Predecir el costo para 100.000 km  ->  X = 100 (porque X está en miles de km)
nuevo_dato = pd.DataFrame({"kilometros": [100]})
prediccion = modelo.predict(nuevo_dato)[0]
print("\nPREDICCIÓN")
pesos = f"{prediccion*1000:,.0f}".replace(",", ".")
print(f"Costo estimado para 100.000 km: {prediccion:.2f} mil COP (≈ ${pesos} COP)")

# Pregunta de análisis
print("\nANÁLISIS")
print(f"Por cada 1.000 km adicionales, el costo de mantenimiento aumenta en promedio {m:.2f} mil COP")
print(f"(unos ${m*1000:.0f} COP). Con un R² de {r2:.4f}, el kilometraje explica casi toda la variación")
print("del costo: a mayor kilometraje, mayor costo de mantenimiento.")

# 2. Gráfica de la relación entre kilómetros y costos
plt.scatter(X["kilometros"], y, label="Costos reales")
plt.plot(X["kilometros"], modelo.predict(X), color="red", label="Línea de regresión")
plt.scatter([100], [prediccion], color="green", marker="*", s=200, label=f"Predicción 100 mil km ({prediccion:.0f})")
plt.xlabel("Kilómetros recorridos (miles)")
plt.ylabel("Costo de mantenimiento (miles de COP)")
plt.title("Regresión lineal: kilometraje y costo de mantenimiento")
plt.legend()
plt.grid()
plt.show()
