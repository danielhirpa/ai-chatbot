from collections.abc import Generator
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

import database

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

database.init_db()
client = genai.Client()


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.get("/history/{session_id}")
async def fetch_history(session_id: str) -> dict[str, list[dict[str, str]]]:
    return {"messages": database.get_messages_for_ui(session_id)}


@app.get("/sessions")
async def fetch_sessions() -> dict[str, list[dict[str, str]]]:
    return {"sessions": database.get_sessions()}


@app.post("/chat/stream")
async def chat_stream_endpoint(req: ChatRequest) -> StreamingResponse:
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    past_history = database.get_history_for_gemini(req.session_id)

    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        history=past_history,
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are a sharp, helpful AI assistant. "
                "Keep answers clear, structured, and practical."
            )
        ),
    )

    def event_generator() -> Generator[str, None, None]:
        full_reply: list[str] = []
        try:
            for chunk in chat.send_message_stream(req.message):
                if chunk.text:
                    full_reply.append(chunk.text)
                    yield chunk.text
        except Exception as exc:
            print(f"Stream error: {exc}")
            yield f"\n\n[Stream error: {exc}]"
            return

        reply_text = "".join(full_reply)
        if reply_text:
            database.save_message(req.session_id, "user", req.message)
            database.save_message(req.session_id, "model", reply_text)

    return StreamingResponse(
        event_generator(), media_type="text/plain; charset=utf-8"
    )