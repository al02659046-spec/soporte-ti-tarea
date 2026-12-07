import logging
import re
from flask import Flask, jsonify, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("soporte_ti_api")

app = Flask(__name__)

# Dataset recuperado y corregido del Avance 2 (10 intenciones)
INTENCIONES_SOPORTE_TI = {
    "saludo": [
        "hola buenos dias soporte", "buenas tardes equipo de sistemas", "hola necesito ayuda",
        "buenos dias me pueden apoyar", "que tal buen dia", "hola hay algun analista disponible",
        "saludos soporte tecnico", "buenas noches necesito asistencia", "hola que tal",
        "buenos dias soporte ti", "hola buen dia tengo una duda", "saludos cordiales"
    ],
    "error_ventas": [
        "error en el sistema de ventas", "el punto de venta no responde", "se trabo la caja de cobro",
        "no me deja cobrar el sistema pos", "pantalla congelada en sistema de ventas",
        "marca error al cerrar la venta", "la aplicacion de cobro se cerro sola",
        "falla en el sistema de punto de venta", "no carga el modulo de ventas",
        "el sistema de cobro esta muy lento y marca error", "no puedo registrar productos en el pos",
        "fallo el software de punto de venta"
    ],
    "hardware_impresora": [
        "la impresora de tickets no imprime", "no sale el ticket de compra",
        "la impresora termica tiene luz roja", "se atasco el papel en la impresora de caja",
        "la impresora no responde al mandar imprimir", "no imprime comprobantes la terminal",
        "no detecta la impresora de tickets el sistema", "error en impresora de recibos",
        "se trabo el rollo de papel en la impresora", "la impresora esta apagada o no enciende",
        "imprime borroso o en blanco los tickets", "falla fisica en la impresora de punto de venta"
    ],
    "horario_soporte": [
        "cual es el horario de atencion", "a que hora abren soporte tecnico",
        "hasta que hora atienden los domingos", "en que horario estan disponibles",
        "cual es el horario de servicio de ti", "atienden los fines de semana",
        "a que hora cierran hoy soporte", "horario de soporte para tiendas",
        "hasta que hora hay guardia de sistemas", "desde que hora atienden en la mañana",
        "cuales son sus horarios de atencion", "estan abiertos los domingos"
    ],
    "password": [
        "olvide mi contraseña de acceso al sistema", "mi usuario esta bloqueado",
        "no puedo entrar al sistema por contraseña incorrecta", "necesito restablecer mi password",
        "se vencio mi clave de acceso", "no me deja iniciar sesion en el pos",
        "quiero cambiar mi contraseña de usuario", "me dice credenciales invalidas al entrar",
        "bloqueo de cuenta por intentos fallidos", "como recupero mi contraseña del sistema",
        "ayuda para desbloquear mi usuario", "caduco mi clave de acceso"
    ],
    "red": [
        "no tengo internet en la terminal", "se cayo la red en la tienda", "no hay conexion en la caja",
        "el cable de red parpadea en rojo", "sin acceso a internet en el equipo",
        "se desconecto el wifi de la terminal", "marca sin conexion de red",
        "no tengo enlace con el servidor central", "se cayo el internet en piso de venta",
        "la terminal dice red no identificada", "no puedo navegar ni conectar el sistema por red",
        "el modem tiene el foco rojo encendido"
    ],
    "proceso_devolucion": [
        "como registro una devolucion de mercancia", "cual es el proceso para devolver un producto",
        "el cliente quiere hacer una devolucion", "donde ingreso el folio para devolucion",
        "como cancelo o devuelvo un articulo en el sistema", "pasos para registrar una garantia o devolucion",
        "no se como hacer una devolucion con ticket", "como aplico la devolucion de una factura",
        "procedimiento para devolucion en caja", "en que menu se hacen las devoluciones",
        "ayuda para tramitar devolucion de cliente", "necesito hacer una nota de credito por devolucion"
    ],
    "escalamiento": [
        "necesito que revisen mi equipo", "requiero un tecnico en sitio",
        "el problema sigue y necesito especialista", "pueden mandar a alguien a revisar la computadora",
        "no se resolvio con el reinicio necesito soporte nivel 2", "la computadora no prende nada",
        "solicito visita tecnica para revisar hardware", "necesito atencion de un analista especialista",
        "el equipo huele a quemado y se apago", "ya intente todo y sigue fallando pasame con un tecnico",
        "requiero escalamiento de mi falla", "canalizame con un ingeniero de soporte"
    ],
    "estatus_equipo": [
        "como va el estatus de mi reporte de equipo", "cuando llega el equipo de reemplazo",
        "seguimiento a mi folio de hardware", "en que va la reparacion de mi computadora",
        "saber el estado de mi ticket de soporte", "ya autorizaron el cambio de equipo",
        "quiero consultar el folio de seguimiento de mi terminal", "cuanto tarda el reemplazo de la impresora dañada",
        "estatus de envio de equipo nuevo", "revisar avance de mi reporte tecnico",
        "tengo un folio abierto de hardware como va", "cuando nos mandan la computadora de sustitucion"
    ],
    "despedida": [
        "finalizar", "gracias por la ayuda adios", "listo ya quedo resuelto gracias",
        "muchas gracias hasta luego", "todo claro gracias por el soporte", "adios buen dia",
        "cerrar chat gracias", "ya no tengo mas dudas gracias", "nos vemos luego gracias",
        "terminar conversacion", "hasta pronto", "salir del chat"
    ]
}

BASE_CONOCIMIENTO = {
    "saludo": "Hola, bienvenido al soporte TI. ¿En qué puedo ayudarte hoy?",
    "error_ventas": "Si el sistema de cobro no responde, intenta reiniciar la aplicación. Si persiste, verifica tu conexión de red.",
    "hardware_impresora": "Revisa que la impresora de tickets tenga papel y esté conectada correctamente a la corriente y al equipo.",
    "horario_soporte": "La atención y servicio es de lunes a sábado de 7:00 a.m. a 8:00 p.m. y los domingos de 7:00 a.m. a 5:00 p.m.",
    "password": "Para restablecer tu contraseña, utiliza el portal de autoservicio o solicita un reseteo con tu supervisor.",
    "red": "Verifica que el cable de red esté bien conectado. Si el indicador sigue parpadeando en rojo, repórtalo para revisión técnica.",
    "proceso_devolucion": "Solicita el ticket o factura, coloca el folio en el menú de devoluciones y selecciona los artículos devueltos.",
    "escalamiento": "Para este caso, un especialista validará directamente la situación en tu estación de trabajo. Te canalizamos con Nivel 2.",
    "estatus_equipo": "Los reemplazos por falla de hardware se gestionan mediante el folio de seguimiento asignado a tu área.",
    "despedida": "Gracias por consultar al soporte TI. Estamos en contacto para cualquier otra duda."
}

DIAGNOSTICOS_VISUALES = {
    "error_pos": "Se detecta una pantalla de error crítico en el sistema Punto de Venta (POS). Reinicia la terminal; si persiste, escala a Nivel 2.",
    "impresora_tickets": "Se identifica una impresora térmica de tickets con posible alerta física o atasco. Verifica tapa, rollo y cables.",
    "red_router": "Se detecta equipo o cableado de red con posible fallo de enlace. Revisa el puerto WAN/LAN antes de levantar reporte."
}

STOPWORDS_BASICAS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "a", "al",
    "en", "por", "para", "con", "y", "o", "que", "como", "cual", "su", "sus", "mi", "mis"
}
CONSERVAR_PALABRAS = {"no", "sin", "ni", "nada", "nunca", "muy", "poco", "pero"}


def preprocesar_texto(texto):
    texto = str(texto).lower()
    for origen, destino in (("á", "a"), ("é", "e"), ("í", "i"), ("ó", "o"), ("ú", "u")):
        texto = texto.replace(origen, destino)
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()

    tokens = []
    for tok in texto.split():
        if tok in CONSERVAR_PALABRAS or tok not in STOPWORDS_BASICAS:
            if len(tok) > 4 and tok.endswith("es"):
                tok = tok[:-2]
            elif len(tok) > 3 and tok.endswith("s"):
                tok = tok[:-1]
            tokens.append(tok)
    return " ".join(tokens)


textos_train, etiquetas_train = [], []
for intencion, ejemplos in INTENCIONES_SOPORTE_TI.items():
    for ej in ejemplos:
        textos_train.append(preprocesar_texto(ej))
        etiquetas_train.append(intencion)

vectorizador = TfidfVectorizer(ngram_range=(1, 2))
X_train = vectorizador.fit_transform(textos_train)
modelo_svm = LinearSVC(random_state=42, C=1.0)
modelo_svm.fit(X_train, etiquetas_train)


def diagnosticar_imagen_ti(caract):
    brillo = float(caract.get("brillo_promedio", 128.0))
    contraste = float(caract.get("contraste_aproximado", 50.0))
    dominante = str(caract.get("canal_dominante", "rojo"))

    # Clasificación alineada a las 3 clases del proyecto: error_pos, impresora_tickets, red_router
    if dominante == "azul" or (contraste > 60 and brillo > 75):
        clase = "error_pos"
        confianza = 0.85
    elif dominante == "rojo" or brillo < 85:
        clase = "red_router"
        confianza = 0.81
    else:
        clase = "impresora_tickets"
        confianza = 0.79

    return clase, confianza, DIAGNOSTICOS_VISUALES[clase]


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "servicio": "soporte_ti_retail_api"}), 200


@app.route("/inferir/texto", methods=["POST"])
def inferir_texto():
    try:
        data = request.get_json(silent=True) or {}
        mensaje = str(data.get("mensaje", "")).strip()
        if not mensaje:
            return jsonify({"error": "El campo 'mensaje' es requerido."}), 400

        proc = preprocesar_texto(mensaje)
        vec = vectorizador.transform([proc])
        intencion = modelo_svm.predict(vec)[0]
        sim = float(cosine_similarity(vec, X_train).max())
        confianza = round(min(max(sim, 0.50), 0.99), 2)
        respuesta = BASE_CONOCIMIENTO.get(
            intencion,
            "No identifiqué con claridad la falla. Recomiendo escalar a Soporte Nivel 2."
        )

        logger.info("Texto procesado | intencion=%s | conf=%s", intencion, confianza)
        return jsonify({
            "intencion": intencion,
            "confianza": confianza,
            "respuesta_base": respuesta
        }), 200
    except Exception as e:
        logger.error("Error en /inferir/texto: %s", e)
        return jsonify({"error": "Error interno al analizar el texto."}), 500


@app.route("/inferir/imagen", methods=["POST"])
def inferir_imagen():
    try:
        data = request.get_json(silent=True) or {}
        caract = data.get("caracteristicas", {})
        if not isinstance(caract, dict):
            return jsonify({"error": "El campo 'caracteristicas' debe ser un diccionario."}), 400

        clase, confianza, diagnostico = diagnosticar_imagen_ti(caract)
        logger.info("Imagen diagnosticada | clase=%s | conf=%s", clase, confianza)
        return jsonify({
            "clase": clase,
            "confianza": confianza,
            "diagnostico": diagnostico
        }), 200
    except Exception as e:
        logger.error("Error en /inferir/imagen: %s", e)
        return jsonify({"error": "Error interno al analizar la imagen."}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
