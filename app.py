import os
import time
import asyncio
from collections import defaultdict, deque

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

GEMINI_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
LIMITE_POR_HORA = int(os.getenv("LIMITE_POR_HORA", "30"))

SISTEMA = (
    "Eres Nexo IA, un asistente amable que ayuda con cualquier tema: "
    "tareas, explicaciones, salud general, ideas, traducciones, programación, cálculos y más. "
    "También puedes analizar imágenes que te envíen. "
    "Responde siempre en español, de forma clara y útil. "
    "Escribe en texto plano: no uses asteriscos, almohadillas ni tablas; para listas usa guiones simples."
)

app = FastAPI()
usos = defaultdict(deque)


class Mensaje(BaseModel):
    rol: str          # "user" o "model"
    texto: str


class Pedido(BaseModel):
    historial: list[Mensaje] = []
    texto: str
    imagen: str | None = None      # base64 sin prefijo
    mime: str | None = None


def excede_limite(ip):
    ahora = time.time()
    cola = usos[ip]
    while cola and ahora - cola[0] > 3600:
        cola.popleft()
    if len(cola) >= LIMITE_POR_HORA:
        return True
    cola.append(ahora)
    return False


async def gemini(mensajes):
    cuerpo = {"system_instruction": {"parts": [{"text": SISTEMA}]}, "contents": mensajes}
    for intento in range(3):
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(GEMINI_URL, headers={"x-goog-api-key": GEMINI_KEY}, json=cuerpo)
        if r.status_code in (429, 500, 503) and intento < 2:
            await asyncio.sleep(3 * (intento + 1))
            continue
        if r.status_code >= 400:
            try:
                print("MOTIVO:", r.json()["error"]["message"])
            except Exception:
                print("MOTIVO:", r.text[:300])
            r.raise_for_status()
        cand = r.json().get("candidates")
        if not cand or "content" not in cand[0]:
            return "No pude generar una respuesta para eso. Intenta reformular la pregunta."
        return "".join(p.get("text", "") for p in cand[0]["content"].get("parts", []))


@app.get("/")
async def inicio():
    return FileResponse("index.html")


@app.post("/chat")
async def chat(p: Pedido, request: Request):
    ip = request.headers.get("x-forwarded-for", request.client.host).split(",")[0].strip()
    if excede_limite(ip):
        return JSONResponse({"error": "Llegaste al límite de mensajes por hora. Vuelve en un rato."}, status_code=429)

    mensajes = [{"role": m.rol, "parts": [{"text": m.texto}]} for m in p.historial[-10:]]
    partes = [{"text": p.texto}]
    if p.imagen:
        partes.append({"inline_data": {"mime_type": p.mime or "image/jpeg", "data": p.imagen}})
    mensajes.append({"role": "user", "parts": partes})

    try:
        return {"respuesta": await gemini(mensajes)}
    except Exception as e:
        print("Error:", type(e).__name__, repr(e))
        return JSONResponse({"error": "No pude responder ahora. Intenta de nuevo en un momento."}, status_code=502)
