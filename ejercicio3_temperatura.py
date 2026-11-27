# ============================================================
# Ejercicio 3. Predicción de la temperatura de un equipo informático
# ============================================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# 1. Identificar X e Y
#    X: tiempo de funcionamiento (horas)
#    Y: temperatura del servidor (°C)
print("VARIABLES")
print("X: tiempo de funcionamiento (horas)")
print("Y: temperatura (°C)")

datos = {
    "horas": [1, 2, 3, 4, 5, 6, 7, 8],
    "temperatura": [25, 28, 31, 35, 38, 42, 45, 49]
}
df = pd.DataFrame(datos)
print("\nDATOS HISTÓRICOS")
print(df)

X = df[["horas"]]
y = df["temperatura"]

# 3. Construir el modelo
modelo = LinearRegression()
modelo.fit(X, y)

# 4. Pendiente e intercepto
m = modelo.coef_[0]
b = modelo.intercept_
print("\nRESULTADOS DEL ENTRENAMIENTO")
print(f"Pendiente (m):  {m:.4f}  -> la temperatura sube {m:.2f} °C por cada hora")
print(f"Intercepto (b): {b:.4f}  -> temperatura estimada al encender (hora 0)")
print(f"Ecuación: Ŷ = {b:.2f} + {m:.2f}X")

# 5. Evaluar con R²
r2 = r2_score(y, modelo.predict(X))
print(f"\nR²: {r2:.4f}")

# 6. Predecir la temperatura después de 10 horas
nuevo_dato = pd.DataFrame({"horas": [10]})
prediccion = modelo.predict(nuevo_dato)[0]
print("\nPREDICCIÓN")
print(f"Temperatura estimada a las 10 horas: {prediccion:.2f} °C")

# Pregunta de análisis: ¿cuándo alcanzaría una temperatura crítica?
# Despejando X de la ecuación:  X = (Ŷ - b) / m
TEMPERATURA_CRITICA = 70  # °C, valor de referencia (se puede ajustar según el fabricante)
horas_criticas = (TEMPERATURA_CRITICA - b) / m
print("\nANÁLISIS")
print(f"Despejando la ecuación, el servidor llegaría a {TEMPERATURA_CRITICA} °C en unas {horas_criticas:.1f} horas.")
print("Sí se puede usar el modelo para anticipar ese momento y programar alertas o pausas de enfriamiento,")
print("pero con cuidado: los datos solo llegan a 8 horas, así que predecir más allá es extrapolar y")
print("en la realidad el sistema de ventilación podría cambiar el comportamiento de la temperatura.")

# 2. Gráfico de dispersión
plt.scatter(X["horas"], y, label="Temperaturas reales")
plt.plot(X["horas"], modelo.predict(X), color="red", label="Línea de regresión")
plt.scatter([10], [prediccion], color="green", marker="*", s=200, label=f"Predicción 10 h ({prediccion:.1f} °C)")
plt.xlabel("Tiempo de funcionamiento (horas)")
plt.ylabel("Temperatura (°C)")
plt.title("Regresión lineal: tiempo de funcionamiento y temperatura")
plt.legend()
plt.grid()
plt.show()
