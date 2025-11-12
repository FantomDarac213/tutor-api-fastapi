# Guarda este código como main.py

import os
import re
from dotenv import load_dotenv
from supabase import create_client, Client
from qdrant_client import QdrantClient
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from llama_index.llms.openai import OpenAI
from llama_index.core import Settings, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core.llms import LLM
from llama_index.core.query_engine import BaseQueryEngine

#CARGAR LLAVES
load_dotenv()

# --- Modelos de Datos de la API ---
# Esto le dice a FastAPI qué esperar como entrada
class ChatRequest(BaseModel):
    user_id: str
    pregunta: str

# Esto le dice a FastAPI qué va a devolver
class ChatResponse(BaseModel):
    respuesta: str

# --- Estado de la Aplicación ---
# Usaremos un diccionario para guardar nuestros modelos cargados
# en lugar de variables globales.
app_state = {}

# --- Lógica de Arranque (Lifespan) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Esto se ejecuta UNA SOLA VEZ, cuando el servidor arranca
    print("Servidor arrancando...")
    print("Cargando variables de entorno...")
    
    # 1. Cargar Clientes (¡Asumimos que las API keys están en el entorno del servidor!)
    supabase_client = create_client(
        os.environ["SB_URL"],
        os.environ["SB_TOKEN"]
    )
    qdrant_client = QdrantClient(
        url=os.environ["QD_URL"],
        api_key=os.environ["QD_TOKEN"]
    )
    
    # 2. Configurar LLM (OpenAI)
    os.environ["OPENAI_API_KEY"] = os.environ["OPENAI_API_KEY"]
    llm = OpenAI(model="gpt-5-mini", temperature=0.1)
    Settings.llm = llm
    
    # 3. Configurar RAG (Qdrant)
    embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    Settings.embed_model = embed_model
    
    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name="educational_content"
    )
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    query_engine = index.as_query_engine(similarity_top_k=3)
    
    # 4. Guardar los modelos en el estado de la app
    app_state["llm"] = llm
    app_state["query_engine"] = query_engine
    app_state["supabase_client"] = supabase_client
    
    print("¡Modelos cargados y listos!")
    
    yield
    
    # Esto se ejecuta cuando el servidor se apaga
    print("Servidor apagándose...")
    app_state.clear()

# --- Creación de la App FastAPI ---
app = FastAPI(lifespan=lifespan)

# --- Endpoint de Salud (Buena práctica) ---
@app.get("/")
async def read_root():
    return {"status": "Tutor API está viva"}

# --- Endpoint Principal del Chat ---
@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    # Obtenemos los modelos desde el estado de la app
    llm = app_state["llm"]
    query_engine = app_state["query_engine"]
    supabase = app_state["supabase_client"]
    
    # Llamamos a nuestra lógica de chat (que ahora está aquí abajo)
    respuesta_texto = chat(
        user_id=request.user_id,
        pregunta=request.pregunta,
        supabase=supabase,
        llm=llm,
        query_engine=query_engine
    )
    
    return ChatResponse(respuesta=respuesta_texto)

# ==========================================================
# TODA TU LÓGICA DE CHAT (COPIADA Y MODIFICADA)
# ==========================================================
# Nota: Todas las funciones ahora aceptan 'supabase', 'llm', y 'query_engine'
# como parámetros para que dejen de ser globales.

def obtener_estado(user_id: str, supabase: Client):
    res = supabase.table("student_progress") \
        .select("*").eq("user_id", user_id).maybe_single().execute()
    
    # Manejo de error si la conexión falla (esto soluciona tu bug anterior)
    if not res:
        print(f"Error: No se pudo conectar a Supabase o la tabla 'student_progress' no existe.")
        return None # Deberíamos manejar este error
    
    if res.data:
        return res.data
    
    nuevo = { "user_id": user_id, "nivel_actual": "basico", "progreso": 0, "puntuacion_confianza": 0, "historial_breve": "", "ultimo_tema": "General" }
    supabase.table("student_progress").insert(nuevo).execute()
    return nuevo

def es_ejercicio(pregunta: str) -> bool:
    # <--- CORREGIDO: Lógica de detección más flexible ---
    pregunta_lower = pregunta.lower().strip()

    # Patrones que pueden estar EN CUALQUIER LUGAR de la frase
    # (Hemos quitado el ancla '^' del inicio)
    patrones_generales = [
        r"\bresuelve\b",
        r"\bcalcula\b",
        r"\bhalla\b",
        r"\bsimplifica\b",
        r"\bopera\b",
        r"\b(cu(a|á)nto es)\b" 
    ]
    for p in patrones_generales:
        if re.search(p, pregunta_lower, re.IGNORECASE):
            return True

    # Patrón para operaciones matemáticas simples (ej. "5+5", "6/8")
    # (Aumentado el límite de 20 a 40 caracteres)
    if len(pregunta_lower) < 40 and re.search(r"[\d\)\(]+[\+\-\*\/\^][\d\)\(]+", pregunta):
        return True

    return False

def es_pregunta_conceptual(pregunta: str) -> bool:
    pregunta_lower = pregunta.lower().strip()
    if pregunta_lower.endswith('?'): return True
    patrones_inicio = [
        r"^\b(qu(e|é))\b", r"^\b(c(o|ó)mo)\b", r"^\b(por qu(e|é))\b",
        r"^\b(para qu(e|é))\b", r"^\b(cu(a|á)l(es)?)\b", r"^\b(d(o|ó)nde)\b",
    ]
    for p in patrones_inicio:
        if re.search(p, pregunta_lower): return True
    patrones_generales = [
        r"\bno entiendo\b", r"\bexpl(i|í)ca(me)?\b", r"\bqu(e|é) significa\b"
    ]
    for p in patrones_generales:
        if re.search(p, pregunta_lower): return True
    return False

def generar_pasos_guiados(user_id: str, pregunta: str, nivel: str, llm: LLM, supabase: Client):
    estilos = { "basico": "...", "intermedio": "...", "avanzado": "..." } # (Lógica de estilos)
    prompt = f"""
Eres un tutor experto... (Tu prompt de generar_pasos_guiados)
Ejercicio del estudiante: {pregunta}
Nivel del estudiante: {nivel}
...
TUTOR_PARA_ESTUDIANTE:
[Tu explicación y pregunta]
"""
    print("Tutor: Generando plan de estudio...")
    texto_completo = llm.complete(prompt).text

    print("Tutor: Guardando estado del ejercicio...")
    supabase.table("student_exercise_state").upsert({
        "user_id": user_id, "pregunta_original": pregunta,
        "plan_completo": texto_completo, "historial_chat": texto_completo,
        "paso_actual": 1
    }, on_conflict="user_id").execute()

    if "TUTOR_PARA_ESTUDIANTE:" in texto_completo:
        return texto_completo.split("TUTOR_PARA_ESTUDIANTE:")[-1].strip()
    return texto_completo

def continuar_dialogo(user_id: str, respuesta_estudiante: str, ejercicio: dict, llm: LLM, supabase: Client):
    plan_original = ejercicio["plan_completo"]
    historial = ejercicio["historial_chat"]
    paso_actual = ejercicio["paso_actual"]
    prompt = f"""
Eres un tutor de matemáticas... (Tu prompt de continuar_dialogo)
PLAN ORIGINAL: {plan_original}
HISTORIAL: {historial}
RESPUESTA DEL ESTUDIANTE: {respuesta_estudiante}
...
Responde directamente al estudiante:
"""
    print("Tutor: Evaluando respuesta y continuando...")
    texto_nuevo = llm.complete(prompt).text
    respuesta_tutor = texto_nuevo.strip()
    nuevo_historial = historial + f"\n\nEstudiante: {respuesta_estudiante}\n\nTutor: {respuesta_tutor}"

    frases_fin = ["excelente trabajo", "muy bien hecho", "puedo ayudarte"]
    if any(frase in respuesta_tutor.lower() for frase in frases_fin):
        print("Tutor: Ejercicio completado. Borrando estado.")
        supabase.table("student_exercise_state").delete().eq("user_id", user_id).execute()
        return respuesta_tutor

    supabase.table("student_exercise_state").update({
        "paso_actual": paso_actual + 1,
        "historial_chat": nuevo_historial
    }).eq("user_id", user_id).execute()
    return respuesta_tutor

def adaptar_respuesta(nivel: str, contexto: str, pregunta: str, llm: LLM):
    estilos = { "basico": "...", "intermedio": "...", "avanzado": "..." }
    prompt = f"""
Eres un tutor paciente... (Tu prompt de adaptar_respuesta)
Nivel: {nivel}
Estilo: {estilos[nivel]}
Contexto RAG: {contexto}
Pregunta: {pregunta}
Responde:
"""
    print("Tutor: Respondiendo pregunta conceptual con RAG...")
    return llm.complete(prompt).text.strip()

# --- El Orquestador Principal (Ahora refactorizado) ---
def chat(user_id: str, pregunta: str, supabase: Client, llm: LLM, query_engine: BaseQueryEngine) -> str:
    estado = obtener_estado(user_id, supabase)
    if not estado:
        return "Error: No se pudo obtener el estado del usuario."
        
    nivel = estado["nivel_actual"]
    es_ej = es_ejercicio(pregunta)
    es_con = es_pregunta_conceptual(pregunta)

    resp = supabase.table("student_exercise_state") \
        .select("*").eq("user_id", user_id).maybe_single().execute()
    ejercicio_activo = None if resp is None or resp.data is None else resp.data

    if ejercicio_activo:
        if es_ej:
            print("Tutor: Detectado nuevo ejercicio. Reiniciando estado...")
            supabase.table("student_exercise_state").delete().eq("user_id", user_id).execute()
            return generar_pasos_guiados(user_id, pregunta, nivel, llm, supabase)
        elif es_con:
            print("Tutor: Detectada pregunta conceptual (interrupción). Usando RAG...")
            contexto = query_engine.query(pregunta).response
            return adaptar_respuesta(nivel, contexto, pregunta, llm)
        else:
            return continuar_dialogo(user_id, pregunta, ejercicio_activo, llm, supabase)
    else:
        if es_ej:
            return generar_pasos_guiados(user_id, pregunta, nivel, llm, supabase)
        else:
            print("Tutor: Respondiendo pregunta conceptual (RAG)...")
            contexto = query_engine.query(pregunta).response
            return adaptar_respuesta(nivel, contexto, pregunta, llm)