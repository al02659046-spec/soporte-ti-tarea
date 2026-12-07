import json
import logging
import os
import urllib.request
import numpy as np
import streamlit as st
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("soporte_ti_app")

API_URL = os.getenv("SOPORTE_API_URL", "http://127.0.0.1:5000")

st.set_page_config(page_title="Soporte TI Retail", page_icon="🛠️", layout="wide")
st.title("Asistente Multimodal de Soporte TI")
st.caption("Atención a incidencias en piso de venta mediante NLP, Visión por Computadora y Agente Híbrido.")

if "historial_chat" not in st.session_state:
    st.session_state.historial_chat = []

if "ultima_prediccion" not in st.session_state:
    st.session_state.ultima_prediccion = None


def extraer_caracteristicas(imagen):
    imagen_rgb = imagen.convert("RGB").resize((224, 224))
    arreglo = np.array(imagen_rgb)
    promedio_rgb = arreglo.mean(axis=(0, 1))
    desviacion_rgb = arreglo.std(axis=(0, 1))

    brillo = promedio_rgb.mean()
    contraste = desviacion_rgb.mean()
    canal_dominante = ["rojo", "verde", "azul"][int(np.argmax(promedio_rgb))]

    return {
        "brillo_promedio": round(float(brillo), 2),
        "contraste_aproximado": round(float(contraste), 2),
        "canal_dominante": canal_dominante
    }


def post_api(ruta, payload):
    req = urllib.request.Request(
        f"{API_URL}{ruta}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=3) as resp:
        return json.loads(resp.read().decode("utf-8"))


def consultar_nlp(mensaje):
    try:
        return post_api("/inferir/texto", {"mensaje": mensaje})
    except Exception as exc:
        logger.warning("Fallback local NLP activado: %s", exc)
        m = mensaje.lower()
        if any(k in m for k in ["venta", "caja", "pos", "cobro"]):
            return {"intencion": "error_ventas", "confianza": 0.72, "respuesta_base": "Si el sistema de cobro no responde, reinicia la aplicación y verifica tu red."}
        if any(k in m for k in ["impresora", "ticket", "papel"]):
            return {"intencion": "hardware_impresora", "confianza": 0.72, "respuesta_base": "Revisa que la impresora tenga papel y esté bien conectada."}
        if any(k in m for k in ["red", "internet", "wifi", "conexion"]):
            return {"intencion": "red", "confianza": 0.72, "respuesta_base": "Verifica el cable de red; si parpadea en rojo, repórtalo."}
        if any(k in m for k in ["contraseña", "password", "clave", "usuario", "bloqueado"]):
            return {"intencion": "password", "confianza": 0.72, "respuesta_base": "Solicita reseteo de contraseña con tu supervisor o portal autorizado."}
        if any(k in m for k in ["devolucion", "devolver", "factura"]):
            return {"intencion": "proceso_devolucion", "confianza": 0.72, "respuesta_base": "Ingresa el folio del ticket o factura en el menú de devoluciones."}
        if any(k in m for k in ["estatus", "folio", "reemplazo"]):
            return {"intencion": "estatus_equipo", "confianza": 0.72, "respuesta_base": "Consulta el avance con el folio de seguimiento asignado a tu área."}
        if any(k in m for k in ["horario", "hora", "abren", "cierran"]):
            return {"intencion": "horario_soporte", "confianza": 0.72, "respuesta_base": "Lunes a sábado de 7:00 a.m. a 8:00 p.m. y domingos de 7:00 a.m. a 5:00 p.m."}
        if any(k in m for k in ["tecnico", "escalar", "revisen", "nivel 2"]):
            return {"intencion": "escalamiento", "confianza": 0.72, "respuesta_base": "Canalizando reporte a Soporte Nivel 2."}
        return {"intencion": "consulta_general", "confianza": 0.60, "respuesta_base": "Indícame si tu falla es en caja/POS, impresora, red, accesos o devoluciones."}


def consultar_vision(caracteristicas):
    try:
        return post_api("/inferir/imagen", {"caracteristicas": caracteristicas})
    except Exception as exc:
        logger.warning("Fallback local visión activado: %s", exc)
        dominante = caracteristicas["canal_dominante"]
        contraste = caracteristicas["contraste_aproximado"]
        if dominante == "azul" or contraste > 60:
            return {"clase": "error_pos", "confianza": 0.80, "diagnostico": "Posible pantalla de error en POS. Reinicia la terminal."}
        if dominante == "rojo":
            return {"clase": "red_router", "confianza": 0.78, "diagnostico": "Posible alerta en equipo o cableado de red."}
        return {"clase": "impresora_tickets", "confianza": 0.75, "diagnostico": "Posible incidencia física en impresora de tickets."}


def responder_agente_hibrido(mensaje, evidencia_visual=None):
    nlp_res = consultar_nlp(mensaje)
    intencion = nlp_res.get("intencion", "consulta_general")
    confianza = float(nlp_res.get("confianza", 0.5))
    salida = f"**[Intención: `{intencion}` | Confianza: {confianza*100:.0f}%]**\n\n{nlp_res.get('respuesta_base', '')}"

    if evidencia_visual:
        clase_img = evidencia_visual["clase"]
        conf_img = evidencia_visual["confianza"]
        diag_img = evidencia_visual["diagnostico"]
        salida += f"\n\n**Evidencia visual (`{clase_img}` - {conf_img*100:.0f}%):** {diag_img}"

    if intencion == "escalamiento" or confianza < 0.55:
        salida += "\n\n**Acción del Agente:** Se escala el ticket a Soporte Nivel 2."

    return salida


col_chat, col_img = st.columns([1.4, 1])

with col_img:
    st.subheader("1. Evidencia Visual (Opcional)")
    archivo = st.file_uploader("Sube foto de pantalla, impresora o router", type=["jpg", "jpeg", "png"])
    if archivo is not None:
        imagen = Image.open(archivo)
        st.image(imagen, use_container_width=True)
        if st.button("Analizar imagen", use_container_width=True):
            caract = extraer_caracteristicas(imagen)
            st.session_state.ultima_prediccion = consultar_vision(caract)

    if st.session_state.ultima_prediccion is not None:
        pred = st.session_state.ultima_prediccion
        st.success(f"Clase detectada: **{pred['clase']}** ({pred['confianza']*100:.0f}%)")
        st.write(pred["diagnostico"])
        if st.button("Limpiar imagen", use_container_width=True):
            st.session_state.ultima_prediccion = None
            st.rerun()

with col_chat:
    st.subheader("2. Chat con Agente Soporte TI")
    for msg in st.session_state.historial_chat:
        with st.chat_message(msg["rol"]):
            st.markdown(msg["contenido"])

    entrada = st.chat_input("Describe tu incidencia (ej. 'no imprime el ticket', 'error en caja')...")
    if entrada:
        st.session_state.historial_chat.append({"rol": "user", "contenido": entrada})
        respuesta = responder_agente_hibrido(entrada, evidencia_visual=st.session_state.ultima_prediccion)
        st.session_state.historial_chat.append({"rol": "assistant", "contenido": respuesta})
        st.rerun()

    if st.session_state.historial_chat and st.button("Limpiar chat"):
        st.session_state.historial_chat = []
        st.rerun()
