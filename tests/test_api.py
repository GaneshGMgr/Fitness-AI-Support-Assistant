from types import SimpleNamespace

from fastapi.testclient import TestClient

from api import create_app
from chatbot import GeminiAPIError, Lead, MissingAPIKeyError


class FakeChatbot:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def process_message(self, message, history, existing_lead):
        self.calls.append((message, history, existing_lead))
        if self.error:
            raise self.error
        return SimpleNamespace(
            response="Welcome to Pulse Fitness.",
            history=[
                *history,
                {"role": "customer", "text": message},
                {"role": "bot", "text": "Welcome to Pulse Fitness."},
            ],
            lead=Lead(
                name="Sabina Rai",
                phone="9841234567",
                preferred_branch="Thamel",
            ),
        )


def test_chat_endpoint_forwards_state_and_returns_updated_chatbot_result():
    chatbot = FakeChatbot()
    client = TestClient(create_app(chatbot=chatbot))
    history = [{"role": "customer", "text": "Hi"}]
    lead = {"name": None, "phone": None, "preferred_branch": None}

    response = client.post(
        "/api/chat",
        json={"message": "I want to join.", "history": history, "lead": lead},
    )

    assert response.status_code == 200
    assert response.json() == {
        "response": "Welcome to Pulse Fitness.",
        "history": [
            {"role": "customer", "text": "Hi"},
            {"role": "customer", "text": "I want to join."},
            {"role": "bot", "text": "Welcome to Pulse Fitness."},
        ],
        "lead": {
            "name": "Sabina Rai",
            "phone": "9841234567",
            "preferred_branch": "Thamel",
        },
    }
    assert chatbot.calls == [("I want to join.", history, lead)]


def test_chat_endpoint_rejects_blank_messages():
    client = TestClient(create_app(chatbot=FakeChatbot()))

    response = client.post("/api/chat", json={"message": "   "})

    assert response.status_code == 422
    assert "message" in response.json()["detail"].lower()


def test_chat_endpoint_reports_missing_gemini_credentials():
    client = TestClient(
        create_app(chatbot=FakeChatbot(error=MissingAPIKeyError("missing key")))
    )

    response = client.post("/api/chat", json={"message": "Hello"})

    assert response.status_code == 503
    assert response.json()["detail"] == "missing key"


def test_chat_endpoint_reports_provider_rate_limit_without_fallback():
    client = TestClient(
        create_app(chatbot=FakeChatbot(error=GeminiAPIError(429)))
    )

    response = client.post("/api/chat", json={"message": "Hello"})

    assert response.status_code == 429
    assert "rate limit" in response.json()["detail"]
    assert len(client.app.state.chatbot.calls) == 1


def test_app_serves_the_frontend_and_its_stylesheet():
    client = TestClient(create_app(chatbot=FakeChatbot()))

    page = client.get("/")
    stylesheet = client.get("/static/styles.css")

    assert page.status_code == 200
    assert "<title>Pulse Fitness Nepal | Support</title>" in page.text
    assert stylesheet.status_code == 200
    assert "@media (max-width: 560px)" in stylesheet.text
