# -*- coding: utf-8 -*-
"""
app.py
------
Interfaz web del asistente conversacional de orientacion emocional basica.
Ejecutar con:  streamlit run app.py
"""

import streamlit as st
from chatbot_logic import preparar_chatbot, responder

st.set_page_config(page_title="Asistente de Orientacion Emocional", page_icon="💬")

@st.cache_resource
def cargar_modelo():
    return preparar_chatbot()

modelo = cargar_modelo()

st.title("💬 Asistente de Orientacion Emocional Inicial")
st.caption("Prototipo academico - ODS 3: Salud y Bienestar. "
           "Este asistente no reemplaza la atencion psicologica profesional.")

# Mensaje de bienvenida inicial
if "historial" not in st.session_state:
    st.session_state.historial = [
        {"rol": "assistant",
         "texto": "Hola! Soy tu asistente de orientacion emocional. "
                  "Este es un espacio seguro para expresar como te sientes. "
                  "Como te encuentras hoy?"}
    ]

# Mostrar historial
for turno in st.session_state.historial:
    with st.chat_message(turno["rol"]):
        st.write(turno["texto"])

# Entrada del usuario
mensaje = st.chat_input("Escribe como te sientes...")

if mensaje:
    st.session_state.historial.append({"rol": "user", "texto": mensaje})
    with st.chat_message("user"):
        st.write(mensaje)

    r = responder(mensaje, modelo)

    with st.chat_message("assistant"):
        st.write(r["respuesta"])
        # Aviso visual adicional cuando se detecta riesgo
        if r["categoria"] == "riesgo":
            st.error("⚠️ Se han detectado señales de riesgo. "
                     "Por favor busca ayuda profesional de inmediato: Linea 113, opcion 5.")
        with st.expander("Ver analisis (uso interno / pruebas)"):
            st.write("**Categoria detectada:**", r["categoria"])
            st.write("**Confianza del modelo:**", r["confianza"])

    st.session_state.historial.append({"rol": "assistant", "texto": r["respuesta"]})

# Boton para reiniciar la conversacion
with st.sidebar:
    st.subheader("Opciones")
    if st.button("Reiniciar conversacion"):
        st.session_state.historial = [
            {"rol": "assistant",
             "texto": "Hola de nuevo! Como te sientes ahora?"}
        ]
        st.rerun()
    st.divider()
    st.caption("Categorias que reconoce: estres, ansiedad, "
               "tristeza, saludo, despedida y deteccion de riesgo.")
