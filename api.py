from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chatbot import (
    Chatbot,
    GeminiAPIError,
    GeminiResponseError,
    MissingAPIKeyError,
)


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"


class ChatRequest(BaseModel):
    message: str
    history: list[dict[str, str]] = Field(default_factory=list)
    lead: dict[str, str | None] = Field(default_factory=dict)


def create_app(chatbot: Chatbot | None = None) -> FastAPI:
    if chatbot is None:
        load_dotenv(ROOT / ".env")
        chatbot = Chatbot()

    app = FastAPI(title="Pulse Fitness Nepal Support")
    app.state.chatbot = chatbot

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.post("/api/chat")
    def chat(request: ChatRequest):
        if not request.message.strip():
            raise HTTPException(
                status_code=422,
                detail="message must be a non-empty string",
            )

        try:
            result = app.state.chatbot.process_message(
                request.message,
                history=request.history,
                existing_lead=request.lead,
            )
        except MissingAPIKeyError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except GeminiAPIError as error:
            status_code = 429 if error.status_code == 429 else 502
            raise HTTPException(status_code=status_code, detail=str(error)) from error
        except GeminiResponseError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        return {
            "response": result.response,
            "history": result.history,
            "lead": asdict(result.lead),
        }

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
