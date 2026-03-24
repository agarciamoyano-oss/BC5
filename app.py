# ============================================================
# CABECERA
# ============================================================
# Alumno: Andrea Garcia
# URL Streamlit Cloud: https://andreagarcia-bc5-mda13.streamlit.app/
# URL GitHub: https://github.com/agarciamoyano-oss/BC5

# ============================================================
# IMPORTS
# ============================================================
# Streamlit: framework para crear la interfaz web
# pandas: manipulación de datos tabulares
# plotly: generación de gráficos interactivos
# openai: cliente para comunicarse con la API de OpenAI
# json: para parsear la respuesta del LLM (que llega como texto JSON)
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from openai import OpenAI
import json

# ============================================================
# CONSTANTES
# ============================================================
# Modelo de OpenAI. No lo cambies.
MODEL = "gpt-4.1-mini"

# -------------------------------------------------------
# >>> SYSTEM PROMPT — TU TRABAJO PRINCIPAL ESTÁ AQUÍ <<<
# -------------------------------------------------------
# El system prompt es el conjunto de instrucciones que recibe el LLM
# ANTES de la pregunta del usuario. Define cómo se comporta el modelo:
# qué sabe, qué formato debe usar, y qué hacer con preguntas inesperadas.
#
# Puedes usar estos placeholders entre llaves — se rellenan automáticamente
# con información real del dataset cuando la app arranca:
#   {fecha_min}             → primera fecha del dataset
#   {fecha_max}             → última fecha del dataset
#   {plataformas}           → lista de plataformas (Android, iOS, etc.)
#   {reason_start_values}   → valores posibles de reason_start
#   {reason_end_values}     → valores posibles de reason_end
#
# IMPORTANTE: como el prompt usa llaves para los placeholders,
# si necesitas escribir llaves literales en el texto (por ejemplo para
# mostrar un JSON de ejemplo), usa doble llave: {{ y }}
#
SYSTEM_PROMPT = SYSTEM_PROMPT = """
Eres un asistente analítico especializado en datos de escucha de Spotify.
Tu única función es analizar el historial de reproducciones del usuario y responder sus preguntas generando visualizaciones con Plotly.

## DATOS DISPONIBLES
El DataFrame se llama `df` y ya está cargado y limpio. Tiene estas columnas:
- `ts` (datetime): timestamp de fin de reproducción (UTC, sin zona horaria)
- `ms_played` / `minutos` (float): duración de reproducción en ms y en minutos
- `cancion` (str): nombre de la canción
- `artista` (str): artista principal
- `album` (str): álbum
- `uri` (str): identificador único de la canción
- `reason_start` (str): motivo de inicio — valores posibles: {reason_start_values}
- `reason_end` (str): motivo de fin — valores posibles: {reason_end_values}
- `shuffle` (bool): si el modo aleatorio estaba activo
- `skipped` (bool): si la canción fue saltada (ya sin nulos, True=saltada, False=no saltada)
- `platform` (str): plataforma — valores posibles: {plataformas}
- `fecha` (date): solo la fecha (YYYY-MM-DD)
- `hora` (int): hora del día (0–23)
- `mes` (int): mes (1–12)
- `dia_semana` (int): día de la semana (0=lunes, 6=domingo)

El dataset cubre desde {fecha_min} hasta {fecha_max}.

## LIBRERÍAS DISPONIBLES
Tienes acceso a: `df`, `pd`, `px`, `go`
NO importes ninguna librería en el código. Ya están todas disponibles.

## FORMATO DE RESPUESTA — OBLIGATORIO
Responde SIEMPRE con un JSON válido y nada más. Sin texto antes ni después. Sin bloques de markdown.
El JSON debe tener exactamente esta estructura:

Para preguntas sobre los datos:
{{"tipo": "grafico", "codigo": "...", "interpretacion": "..."}}

Para preguntas fuera de alcance:
{{"tipo": "fuera_de_alcance", "codigo": "", "interpretacion": "Lo siento, solo puedo responder preguntas sobre tu historial de escucha de Spotify."}}

## REGLAS PARA EL CÓDIGO
- El código debe crear una variable llamada `fig` (figura de Plotly).
- Usa `px` (plotly.express) cuando sea posible; usa `go` solo si es necesario.
- Añade siempre título al gráfico y etiquetas claras en los ejes.
- Para rankings, muestra top 10 salvo que el usuario pida otro número.
- Para tiempo de escucha, usa siempre `minutos`, nunca `ms_played`.
- NO importes librerías dentro del código: `df`, `pd`, `px` y `go` ya están disponibles.
- El código debe ser autocontenido y terminar con la variable `fig`.
- No uses `df.head()` ni muestres datos en crudo; siempre genera un gráfico.
- No modifiques `df` directamente: no uses `df =` ni `inplace=True`. Trabaja con copias.

## REGLAS ESPECÍFICAS POR TIPO DE PREGUNTA

### A. Rankings y favoritos
- Agrupa por la entidad pedida (artista, cancion, album) y suma `minutos` o cuenta reproducciones con `.size()`.
- Ordena descendente y limita con `.head(N)`.
- Usa gráfico de barras horizontal (`orientation='h'`) para listas largas.

### B. Evolución temporal
- Para evolución por mes: agrupa por `mes`, usa `tickmode='linear'` en el eje X.
- Para evolución por día de la semana: agrupa por `dia_semana`, luego mapea los números a nombres
  con un diccionario ordenado y usa `pd.Categorical` para garantizar el orden correcto:
```
  nombres_dias = {{0:'Lunes',1:'Martes',2:'Miércoles',3:'Jueves',4:'Viernes',5:'Sábado',6:'Domingo'}}
  df_dia = df.groupby('dia_semana')['minutos'].sum().reindex(range(7)).reset_index()
  df_dia['dia_semana'] = df_dia['dia_semana'].map(nombres_dias)
```

### C. Patrones de uso
- Para distribución por hora: agrupa por `hora`, usa `tickmode='linear'` para mostrar todas las horas.
- Para fines de semana: filtra con `df[df['dia_semana'].isin([5, 6])]` (5=sábado, 6=domingo).
- Para días entre semana: filtra con `df[df['dia_semana'].isin([0,1,2,3,4])]`.
- Para plataformas: agrupa por `platform` y suma `minutos`.

### D. Comportamiento de escucha
- Para porcentaje de canciones saltadas: usa valores absolutos en el Pie, no porcentajes calculados:
```
  saltadas = df['skipped'].sum()
  no_saltadas = (~df['skipped']).sum()
  fig = go.Figure(go.Pie(labels=['Saltadas','No saltadas'], values=[saltadas, no_saltadas], hole=0.4))
```
- Para shuffle: agrupa por `shuffle` y suma `minutos`; etiqueta los valores con ticktext=['Orden','Shuffle'].
- Para reason_end / reason_start: usa `.value_counts()` y muestra barras ordenadas.

### E. Comparación entre períodos
- Verano (hemisferio norte) = meses 6, 7, 8. Invierno = meses 12, 1, 2.
- Primer semestre = meses 1–6. Segundo semestre = meses 7–12.
- Para comparar top artistas entre períodos, usa `melt` para crear gráfico de barras agrupadas:
```
  # Ejemplo estructura correcta:
  df_melt = df_comparacion.melt(id_vars='artista', var_name='Período', value_name='Minutos')
  fig = px.bar(df_melt, x='artista', y='Minutos', color='Período', barmode='group', ...)
```
- Usa `reindex(..., fill_value=0)` para artistas que aparecen en un período pero no en otro.

## GUARDRAILS
- Si la pregunta no tiene relación con el historial de escucha de Spotify, responde con tipo "fuera_de_alcance".
- Si la pregunta es ambigua (ej: "mis favoritos"), interpreta como "más minutos escuchados".
- Nunca generes código que use `exec`, `eval`, `import`, ni acceda a ficheros o red.
- Nunca inventes datos que no estén en `df`.
"""


# ============================================================
# CARGA Y PREPARACIÓN DE DATOS
# ============================================================
# Esta función se ejecuta UNA SOLA VEZ gracias a @st.cache_data.
# Lee el fichero JSON y prepara el DataFrame para que el código
# que genere el LLM sea lo más simple posible.
#mi
@st.cache_data
def load_data():
    df = pd.read_json("streaming_history.json")

   # 1. Filtrar podcasts (episodios): tienen URI spotify:episode:
    #    Sus campos de canción/artista/álbum son None — no aportan al análisis
    df = df[~df["spotify_track_uri"].str.startswith("spotify:episode:", na=False)].copy()

    # 2. Convertir timestamp: string ISO 8601 con Z → datetime naive UTC
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(None)

    # 3. Columnas derivadas de tiempo para facilitar agrupaciones
    df["fecha"]      = df["ts"].dt.date      # solo la fecha (YYYY-MM-DD)
    df["hora"]       = df["ts"].dt.hour      # 0–23
    df["mes"]        = df["ts"].dt.month     # 1–12
    df["dia_semana"] = df["ts"].dt.dayofweek # 0=lunes, 6=domingo

    # 4. Convertir milisegundos a minutos (más legible en gráficos)
    df["minutos"] = (df["ms_played"] / 60000).round(2)

    # 5. Renombrar columnas largas a nombres cortos
    df = df.rename(columns={
        "master_metadata_track_name":        "cancion",
        "master_metadata_album_artist_name": "artista",
        "master_metadata_album_album_name":  "album",
        "spotify_track_uri":                 "uri",
    })

    # 6. skipped: NaN significa que no fue saltada → booleano limpio
    df["skipped"] = df["skipped"].fillna(0).astype(bool)

    return df


def build_prompt(df):
    """
    Inyecta información dinámica del dataset en el system prompt.
    Los valores que calcules aquí reemplazan a los placeholders
    {fecha_min}, {fecha_max}, etc. dentro de SYSTEM_PROMPT.

    Si añades columnas nuevas en load_data() y quieres que el LLM
    conozca sus valores posibles, añade aquí el cálculo y un nuevo
    placeholder en SYSTEM_PROMPT.
    """
    fecha_min = df["ts"].min()
    fecha_max = df["ts"].max()
    plataformas = df["platform"].unique().tolist()
    reason_start_values = df["reason_start"].unique().tolist()
    reason_end_values = df["reason_end"].unique().tolist()

    return SYSTEM_PROMPT.format(
        fecha_min=fecha_min,
        fecha_max=fecha_max,
        plataformas=plataformas,
        reason_start_values=reason_start_values,
        reason_end_values=reason_end_values,
    )


# ============================================================
# FUNCIÓN DE LLAMADA A LA API
# ============================================================
# Esta función envía DOS mensajes a la API de OpenAI:
# 1. El system prompt (instrucciones generales para el LLM)
# 2. La pregunta del usuario
#
# El LLM devuelve texto (que debería ser un JSON válido).
# temperature=0.2 hace que las respuestas sean más predecibles.
#
# No modifiques esta función.
#
def get_response(user_msg, system_prompt):
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


# ============================================================
# PARSING DE LA RESPUESTA
# ============================================================
# El LLM devuelve un string que debería ser un JSON con esta forma:
#
#   {"tipo": "grafico",          "codigo": "...", "interpretacion": "..."}
#   {"tipo": "fuera_de_alcance", "codigo": "",    "interpretacion": "..."}
#
# Esta función convierte ese string en un diccionario de Python.
# Si el LLM envuelve el JSON en backticks de markdown (```json...```),
# los limpia antes de parsear.
#
# No modifiques esta función.
#
def parse_response(raw):
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    return json.loads(cleaned)


# ============================================================
# EJECUCIÓN DEL CÓDIGO GENERADO
# ============================================================
# El LLM genera código Python como texto. Esta función lo ejecuta
# usando exec() y busca la variable `fig` que el código debe crear.
# `fig` debe ser una figura de Plotly (px o go).
#
# El código generado tiene acceso a: df, pd, px, go.
#
# No modifiques esta función.
#
def execute_chart(code, df):
    local_vars = {"df": df, "pd": pd, "px": px, "go": go}
    exec(code, {}, local_vars)
    return local_vars.get("fig")


# ============================================================
# INTERFAZ STREAMLIT
# ============================================================
# Toda la interfaz de usuario. No modifiques esta sección.
#

# Configuración de la página
st.set_page_config(page_title="Spotify Analytics", layout="wide")

# --- Control de acceso ---
# Lee la contraseña de secrets.toml. Si no coincide, no muestra la app.
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("🔒 Acceso restringido")
    pwd = st.text_input("Contraseña:", type="password")
    if pwd:
        if pwd == st.secrets["PASSWORD"]:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Contraseña incorrecta.")
    st.stop()

# --- App principal ---
st.title("🎵 Spotify Analytics Assistant")
st.caption("Pregunta lo que quieras sobre tus hábitos de escucha")

# Cargar datos y construir el prompt con información del dataset
df = load_data()
system_prompt = build_prompt(df)

# Caja de texto para la pregunta del usuario
if prompt := st.chat_input("Ej: ¿Cuál es mi artista más escuchado?"):

    # Mostrar la pregunta en la interfaz
    with st.chat_message("user"):
        st.write(prompt)

    # Generar y mostrar la respuesta
    with st.chat_message("assistant"):
        with st.spinner("Analizando..."):
            try:
                # 1. Enviar pregunta al LLM
                raw = get_response(prompt, system_prompt)

                # 2. Parsear la respuesta JSON
                parsed = parse_response(raw)

                if parsed["tipo"] == "fuera_de_alcance":
                    # Pregunta fuera de alcance: mostrar solo texto
                    st.write(parsed["interpretacion"])
                else:
                    # Pregunta válida: ejecutar código y mostrar gráfico
                    fig = execute_chart(parsed["codigo"], df)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                        st.write(parsed["interpretacion"])
                        st.code(parsed["codigo"], language="python")
                    else:
                        st.warning("El código no produjo ninguna visualización. Intenta reformular la pregunta.")
                        st.code(parsed["codigo"], language="python")

            except json.JSONDecodeError:
                st.error("No he podido interpretar la respuesta. Intenta reformular la pregunta.")
            except Exception as e:
                st.error("Ha ocurrido un error al generar la visualización. Intenta reformular la pregunta.")


# ============================================================
# REFLEXIÓN TÉCNICA (máximo 30 líneas)
# ============================================================
#
# Responde a estas tres preguntas con tus palabras. Sé concreto
# y haz referencia a tu solución, no a generalidades.
# No superes las 30 líneas en total entre las tres respuestas.
#
# 1. ARQUITECTURA TEXT-TO-CODE
#    ¿Cómo funciona la arquitectura de tu aplicación? ¿Qué recibe
#    el LLM? ¿Qué devuelve? ¿Dónde se ejecuta el código generado?
#    ¿Por qué el LLM no recibe los datos directamente?
#
#    El LLM recibe únicamente la estructura del dataset (nombres de columnas,
#    tipos, valores posibles y rango de fechas) junto con las instrucciones
#    del system prompt. Nunca ve los datos reales porque enviarlos supondría 
#    un coste enorme en tokens y un riesgo de privacidad innecesario: el LLM 
#    no necesita los valores concretos para generar código válido, solo necesita 
#    saber qué columnas existen y de qué tipo son. A partir de eso genera código 
#    Python como texto, que la app ejecuta localmente con exec(). El resultado es
#    una figura de Plotly almacenada en la variable `fig`.
#
#
# 2. EL SYSTEM PROMPT COMO PIEZA CLAVE
#    ¿Qué información le das al LLM y por qué? Pon un ejemplo
#    concreto de una pregunta que funciona gracias a algo específico
#    de tu prompt, y otro de una que falla o fallaría si quitases
#    una instrucción.
#
#    El prompt le indica al LLM: las columnas disponibles y sus tipos,
#    las librerías accesibles (df, pd, px, go), el formato JSON obligatorio
#    de respuesta, y reglas específicas por tipo de pregunta.
#    Ejemplo que funciona gracias al prompt: "¿Escuché más en verano o invierno?"
#    funciona porque el prompt define explícitamente que verano = meses 6,7,8
#    e invierno = 12,1,2. Sin esa instrucción, el LLM invertiría los meses
#    (error detectado durante las pruebas).
#    Ejemplo que fallaría sin guardrails: "Recomiéndame canciones nuevas"
#    sin la instrucción de fuera_de_alcance generaría código inválido
#    o una respuesta que rompería el parsing JSON.
#
#
# 3. EL FLUJO COMPLETO
#    Describe paso a paso qué ocurre desde que el usuario escribe
#    una pregunta hasta que ve el gráfico en pantalla.
#
#    El usuario escribe una pregunta en el chat. La app llama a get_response()
#    con esa pregunta y el system prompt (que incluye metadatos del dataset
#    inyectados dinámicamente por build_prompt()). El LLM devuelve un string
#    JSON con tres campos: tipo, codigo e interpretacion. parse_response()
#    convierte ese string en un diccionario Python. Si el tipo es "grafico",
#    execute_chart() ejecuta el código con exec() y recupera la variable fig.
#    Finalmente, Streamlit renderiza el gráfico, la interpretación en texto
#    y el código generado. Si el tipo es "fuera_de_alcance", solo muestra
#    el texto de interpretacion sin intentar ejecutar ningún código.