# ============================================================
# Ejercicio 4. Predicción de la duración de la batería de un celular
# ============================================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Identificar X e Y
#    X: horas de uso diario
#    Y: duración de la batería (horas)
print("VARIABLES")
print("X: horas de uso diario")
print("Y: duración de la batería (horas)")

datos = {
    "uso_diario": [1, 2, 3, 4, 5, 6, 7, 8],
    "duracion": [18, 16, 15, 13, 11, 10, 8, 7]
}
df = pd.DataFrame(datos)
print("\nDATOS HISTÓRICOS")
print(df)

X = df[["uso_diario"]]
y = df["duracion"]

# 3. Entrenar el modelo
modelo = LinearRegression()
modelo.fit(X, y)

# 4. Analizar la pendiente
m = modelo.coef_[0]
b = modelo.intercept_
print("\nRESULTADOS DEL ENTRENAMIENTO")
print(f"Pendiente (m):  {m:.4f}")
print(f"Intercepto (b): {b:.4f}")
print(f"Ecuación: Ŷ = {b:.2f} - {abs(m):.2f}X")
print(f"La pendiente es negativa: por cada hora de uso diario, la batería dura {abs(m):.2f} horas menos.")

# 5. Evaluar con R² y MAE
predicciones = modelo.predict(X)
r2 = r2_score(y, predicciones)
mae = mean_absolute_error(y, predicciones)
print(f"\nR²:  {r2:.4f}")
print(f"MAE: {mae:.4f} horas  (en promedio el modelo se equivoca {mae*60:.0f} minutos)")

# 6. Predecir la duración para 9 horas de uso
nuevo_dato = pd.DataFrame({"uso_diario": [9]})
prediccion = modelo.predict(nuevo_dato)[0]
print("\nPREDICCIÓN")
print(f"Duración estimada con 9 horas de uso diario: {prediccion:.2f} horas")

# Pregunta de análisis
print("\nANÁLISIS")
print("La pendiente es negativa porque existe una relación inversa: cuando aumenta X (horas de uso),")
print("disminuye Y (duración de la batería). Usar más el celular consume más energía, así que la carga")
print("se agota antes. Gráficamente, la recta baja de izquierda a derecha.")

# 2. Gráfico de dispersión
plt.scatter(X["uso_diario"], y, label="Duración real")
plt.plot(X["uso_diario"], predicciones, color="red", label="Línea de regresión")
plt.scatter([9], [prediccion], color="green", marker="*", s=200, label=f"Predicción 9 h ({prediccion:.1f} h)")
plt.xlabel("Horas de uso diario")
plt.ylabel("Duración de la batería (horas)")
plt.title("Regresión lineal: uso diario y duración de la batería")
plt.legend()
plt.grid()
plt.show()
