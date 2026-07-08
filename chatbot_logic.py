# -*- coding: utf-8 -*-
"""
chatbot_logic.py
----------------
Logica del asistente conversacional de orientacion emocional basica.

Flujo:
  1. Se entrena un clasificador (TF-IDF + Naive Bayes) a partir del dataset CSV.
  2. Ante un mensaje del usuario, primero se revisa una capa de seguridad por
     palabras clave de riesgo (tiene prioridad sobre el modelo).
  3. Si no hay riesgo, el modelo predice la categoria del mensaje.
  4. Si la confianza del modelo es muy baja, se responde de forma neutral
     pidiendo mas informacion (evita respuestas fuera de lugar).
  5. Se selecciona una respuesta empatica desde el banco de respuestas.
"""

import os
import random
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

RUTA_DATASET = "dataset_emociones.csv"

# Umbral minimo de confianza. Si el modelo no supera este valor,
# el chatbot pide mas informacion en lugar de arriesgar una respuesta.
UMBRAL_CONFIANZA = 0.25

# ---------------------------------------------------------------------
# Capa de seguridad: palabras/frases clave de riesgo.
# Se revisa ANTES que el modelo, por ser el caso mas sensible.
# ---------------------------------------------------------------------
FRASES_RIESGO = [
    "no quiero vivir", "no quiero seguir viviendo", "quiero morir",
    "quiero desaparecer", "pienso en desaparecer", "hacerme dano",
    "hacerme daño", "no vale la pena seguir", "no vale la pena vivir",
    "que todo terminara", "acabar con todo", "no le veo sentido a mi vida",
    "mejor no existir", "soy una carga", "no aguanto mas", "no aguanto más",
    "no encuentro razones para seguir",
]

# ---------------------------------------------------------------------
# Banco de respuestas por categoria
# ---------------------------------------------------------------------
RESPUESTAS = {
    "estres": [
        "Entiendo que sientas que son demasiadas cosas a la vez. Intenta anotar tus tareas por orden de urgencia y avanzar en bloques cortos de tiempo; a veces ayuda mas ir poco a poco que intentar todo junto.",
        "Suena a que has tenido una carga academica fuerte. Podrias probar la tecnica Pomodoro: 25 minutos de estudio y 5 de descanso, para que se sienta mas manejable.",
        "Es normal sentirse sobrepasado cuando se acumulan las entregas. Recuerda darte tambien pequenos momentos de descanso; rendir mejor no significa estudiar sin parar.",
    ],
    "ansiedad": [
        "Es valido sentir nervios antes de hablar frente a otros. Una respiracion lenta (inhalar 4 segundos, sostener 4, exhalar 4) justo antes puede ayudarte a sentirte con mas control.",
        "El miedo a ser juzgado le pasa a muchisima gente. Practicar en voz alta lo que vas a decir, aunque sea frente a un espejo, suele dar algo mas de seguridad.",
        "Entiendo esa ansiedad antes de exponer. Recuerda que un pequeno error no arruina tu presentacion; concentrate en transmitir tu idea, no en ser perfecto.",
    ],
    "tristeza": [
        "Lamento que te sientas asi. No siempre hace falta un motivo claro para estar triste, y esta bien darte un espacio para procesarlo. Salir a caminar o hablar con alguien de confianza puede ayudar.",
        "Gracias por compartir como te sientes. Cuidar cosas pequenas, como dormir bien o hacer algo que disfrutes, puede aliviar un poco los dias mas pesados.",
        "Sentirse desanimado a veces forma parte de la vida. Si esta sensacion se mantiene por mucho tiempo, conversar con alguien cercano o un profesional puede ser de gran ayuda.",
    ],
    "saludo": [
        "Hola! Soy tu asistente de orientacion emocional. Estoy aqui para escucharte. Como te sientes hoy?",
        "Hola! Que gusto que estes aqui. Cuentame, como te sientes en este momento?",
        "Hola! Este es un espacio para que puedas expresar como te sientes. En que puedo acompanarte hoy?",
    ],
    "despedida": [
        "Me alegra haber podido acompanarte un poco. Recuerda que puedes volver cuando lo necesites. Cuidate mucho!",
        "Gracias a ti por confiar en este espacio. Aqui estare si necesitas hablar de nuevo. Que estes bien!",
        "Un gusto acompanarte. No dudes en volver cuando quieras conversar. Cuidate!",
    ],
    "riesgo": [
        "Lo que me cuentas es muy serio y quiero que sepas que no estas solo/a. Por favor comunicate ahora con la Linea 113, opcion 5 (salud mental del Minsa), o con un servicio de emergencia de tu localidad; ellos pueden brindarte la ayuda que necesitas en este momento.",
    ],
    "sin_categoria": [
        "Estoy aqui para escucharte. Cuentame un poco mas sobre como te sientes para poder acompanarte mejor.",
        "Gracias por escribir. Puedes contarme con mas detalle como te sientes? Asi podre orientarte mejor.",
    ],
}


def cargar_dataset(ruta=RUTA_DATASET):
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            "No se encontro " + ruta + ". Ejecuta primero: python generar_dataset.py"
        )
    return pd.read_csv(ruta, encoding="utf-8")


def entrenar_modelo(df):
    """Entrena un pipeline TF-IDF + Naive Bayes con el dataset."""
    modelo = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("nb", MultinomialNB()),
    ])
    modelo.fit(df["texto"], df["categoria"])
    return modelo


def normalizar(texto):
    return texto.lower().strip()


def detectar_riesgo(texto):
    texto = normalizar(texto)
    return any(frase in texto for frase in FRASES_RIESGO)


def responder(texto, modelo):
    """Devuelve la categoria detectada, la confianza y la respuesta."""
    # 1) Capa de seguridad (prioritaria)
    if detectar_riesgo(texto):
        return {
            "mensaje": texto,
            "categoria": "riesgo",
            "confianza": 1.0,
            "respuesta": random.choice(RESPUESTAS["riesgo"]),
        }

    # 2) Prediccion del modelo
    categoria = modelo.predict([texto])[0]
    confianza = float(modelo.predict_proba([texto]).max())

    # 3) Si la confianza es muy baja, pedir mas informacion
    if confianza < UMBRAL_CONFIANZA:
        categoria_respuesta = "sin_categoria"
    else:
        categoria_respuesta = categoria

    return {
        "mensaje": texto,
        "categoria": categoria if confianza >= UMBRAL_CONFIANZA else "sin_categoria",
        "confianza": round(confianza, 3),
        "respuesta": random.choice(RESPUESTAS[categoria_respuesta]),
    }


def preparar_chatbot():
    df = cargar_dataset()
    return entrenar_modelo(df)


if __name__ == "__main__":
    modelo = preparar_chatbot()
    print("Modelo entrenado. Escribe un mensaje (o 'salir'):\n")
    while True:
        entrada = input("Tu: ")
        if entrada.lower() in ("salir", "exit", "quit"):
            print("Bot: Cuidate mucho. Hasta pronto!")
            break
        r = responder(entrada, modelo)
        print("Bot: " + r["respuesta"])
        print("     [categoria: " + r["categoria"] + " | confianza: " + str(r["confianza"]) + "]\n")
