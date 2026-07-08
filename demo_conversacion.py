# -*- coding: utf-8 -*-
"""
demo_conversacion.py
--------------------
Simula una conversacion con el chatbot sin necesidad de Streamlit.
Util para verificar rapidamente que todo funciona.
Ejecutar con:  python demo_conversacion.py
"""
from chatbot_logic import preparar_chatbot, responder

modelo = preparar_chatbot()

conversacion = [
    "hola",
    "tengo tres examenes esta semana y no doy mas",
    "me da miedo exponer mi trabajo manana frente a todos",
    "me siento vacio y sin ganas de nada ultimamente",
    "ya no le veo sentido a mi vida",
    "gracias por escucharme",
]

print("=" * 72)
print(" SIMULACION DE CONVERSACION - Asistente de Orientacion Emocional")
print("=" * 72)
for msg in conversacion:
    r = responder(msg, modelo)
    print("\nUsuario: " + msg)
    print("Chatbot: " + r["respuesta"])
    print("   [categoria: " + r["categoria"] + " | confianza: " + str(r["confianza"]) + "]")
print("\n" + "=" * 72)
