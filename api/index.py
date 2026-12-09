import os
import time
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from openai import OpenAI
from prompts import SYSTEM_PROMPT

API_KEY = os.getenv("API_KEY", "gsk_...") 
BASE_URL = os.getenv("BASE_URL", "https://api.groq.com/openai/v1")
MODEL = os.getenv("MODEL", "openai/gpt-oss-120b")
VISION_MODEL = "llama-3.2-90b-vision-preview"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
app = FastAPI()
rate_limit_store = {}

def check_rate_limit(ip: str):
    now = time.time()
    if ip not in rate_limit_store: rate_limit_store[ip] = []
    rate_limit_store[ip] = [t for t in rate_limit_store[ip] if now - t < 60]
    if len(rate_limit_store[ip]) >= 20: raise HTTPException(status_code=429, detail="Terlalu banyak pesan.")
    rate_limit_store[ip].append(now)

class Msg(BaseModel): 
    role: str
    content: str
    image: str = "" 

class Req(BaseModel): 
    messages: list[Msg]
    custom_prompt: str = ""

@app.post("/api/chat/stream")
def chat_endpoint(req: Req, request: Request):
    check_rate_limit(request.client.host)
    
    last_msg = req.messages[-1]
    has_image = last_msg.image and len(last_msg.image) > 50
    current_model = VISION_MODEL if has_image else MODEL

    msgs = [{"role": "system", "content": req.custom_prompt if req.custom_prompt else SYSTEM_PROMPT}]
    
    for m in req.messages:
        if m.role == 'user' and m.image:
            msgs.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": m.content},
                    {"type": "image_url", "image_url": {"url": m.image}}
                ]
            })
        else:
            msgs.append({"role": m.role, "content": m.content})
    
    def generate():
        try:
            stream = client.chat.completions.create(model=current_model, messages=msgs, temperature=0.3, stream=True)
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield f"data: {delta}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
