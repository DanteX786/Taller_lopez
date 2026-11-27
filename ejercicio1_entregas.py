# ============================================================
# Ejercicio 1. Predicción del tiempo de entrega de pedidos
# ============================================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# 1. Identificar las variables
#    X (independiente): distancia recorrida en km  -> el dato que tenemos
#    Y (dependiente):   tiempo de entrega en minutos -> lo que queremos predecir
print("VARIABLES")
print("X (independiente): distancia (km)")
print("Y (dependiente):   tiempo de entrega (minutos)")

# 2. Crear el conjunto de datos con Pandas
datos = {
    "distancia": [2, 4, 6, 8, 10, 12, 14, 16],
    "tiempo": [12, 18, 25, 30, 38, 43, 50, 55]
}
df = pd.DataFrame(datos)
print("\nDATOS HISTÓRICOS")
print(df)

X = df[["distancia"]]
y = df["tiempo"]

# 4. Entrenar el modelo de regresión lineal
modelo = LinearRegression()
modelo.fit(X, y)

# 5. Ecuación de la recta
m = modelo.coef_[0]
b = modelo.intercept_
print("\nRESULTADOS DEL ENTRENAMIENTO")
print(f"Pendiente (m):  {m:.4f}")
print(f"Intercepto (b): {b:.4f}")
print(f"Ecuación: Ŷ = {b:.2f} + {m:.2f}X")

# 6. Evaluar el modelo con R²
r2 = r2_score(y, modelo.predict(X))
print(f"\nR²: {r2:.4f}")

# 7. Predecir el tiempo para 20 km
nuevo_dato = pd.DataFrame({"distancia": [20]})
prediccion = modelo.predict(nuevo_dato)[0]
print(f"\nPREDICCIÓN")
print(f"Tiempo estimado para 20 km: {prediccion:.2f} minutos")

# Pregunta de análisis
print("\nANÁLISIS")
print(f"Por cada kilómetro adicional, el tiempo de entrega aumenta en promedio {m:.2f} minutos.")
print(f"El R² de {r2:.4f} indica que la distancia explica el {r2*100:.1f}% de la variación del tiempo,")
print("por lo que la distancia influye de forma directa y muy fuerte en el tiempo de entrega.")

# 3. Gráfico de dispersión con la línea de regresión
plt.scatter(X["distancia"], y, label="Tiempos reales")
plt.plot(X["distancia"], modelo.predict(X), color="red", label="Línea de regresión")
plt.scatter([20], [prediccion], color="green", marker="*", s=200, label=f"Predicción 20 km ({prediccion:.1f} min)")
plt.xlabel("Distancia (km)")
plt.ylabel("Tiempo de entrega (minutos)")
plt.title("Regresión lineal: distancia y tiempo de entrega")
plt.legend()
plt.grid()
plt.show()
