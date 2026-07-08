# -*- coding: utf-8 -*-
"""
evaluacion.py
-------------
Entrena el modelo con el dataset y evalua su desempeno mediante:
  - Division train/test (80/20 estratificada)
  - Exactitud (accuracy) sobre el conjunto de prueba
  - Reporte de clasificacion (precision, recall, f1 por categoria)
  - Matriz de confusion (guardada como imagen)
  - Una tabla de mensajes de prueba manuales
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from chatbot_logic import cargar_dataset, responder, entrenar_modelo

df = cargar_dataset()
print("Dataset:", len(df), "filas")
print(df["categoria"].value_counts(), "\n")

X_train, X_test, y_train, y_test = train_test_split(
    df["texto"], df["categoria"],
    test_size=0.2, random_state=42, stratify=df["categoria"]
)

modelo = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("nb", MultinomialNB()),
])
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Exactitud (accuracy) en test:", round(acc, 3))
print("\nReporte de clasificacion:\n")
print(classification_report(y_test, y_pred, zero_division=0))

etiquetas = sorted(df["categoria"].unique())
cm = confusion_matrix(y_test, y_pred, labels=etiquetas)

fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(etiquetas)))
ax.set_yticks(range(len(etiquetas)))
ax.set_xticklabels(etiquetas, rotation=45, ha="right")
ax.set_yticklabels(etiquetas)
ax.set_xlabel("Prediccion")
ax.set_ylabel("Valor real")
ax.set_title("Matriz de confusion (conjunto de prueba)")
for i in range(len(etiquetas)):
    for j in range(len(etiquetas)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max()/2 else "black")
plt.colorbar(im)
plt.tight_layout()
plt.savefig("matriz_confusion.png", dpi=150)
print("\nMatriz de confusion guardada en matriz_confusion.png")

modelo_full = entrenar_modelo(df)
pruebas = [
    ("hola, buenas tardes", "saludo"),
    ("tengo un monton de trabajos y no me alcanza el tiempo", "estres"),
    ("me da panico exponer frente a la clase", "ansiedad"),
    ("me siento vacio y sin ganas de nada", "tristeza"),
    ("ya no le veo sentido a mi vida", "riesgo"),
    ("gracias por acompanarme, me sirvio mucho", "despedida"),
    ("estoy muy nervioso por mi presentacion", "ansiedad"),
    ("no puedo con tantas tareas y examenes", "estres"),
]

print("\n--- Pruebas con mensajes nuevos ---")
print("{:52} | {:10} | {:10} | OK".format("Mensaje", "Esperado", "Detectado"))
print("-" * 92)
aciertos = 0
for msg, esperado in pruebas:
    r = responder(msg, modelo_full)
    ok = r["categoria"] == esperado
    aciertos += int(ok)
    print("{:52} | {:10} | {:10} | {}".format(msg[:50], esperado, r["categoria"], "OK" if ok else "X"))
print("-" * 92)
print("Aciertos en pruebas manuales: {}/{} ({:.0f}%)".format(
    aciertos, len(pruebas), aciertos/len(pruebas)*100))
