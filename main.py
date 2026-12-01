import re
import base64
import hashlib
import hmac
import json
import os
import urllib.error
import urllib.request
from urllib.parse import parse_qs
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4
from xml.sax.saxutils import escape

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

try:
    from dotenv import dotenv_values, load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    dotenv_values = None
    pass

from knowledge_base import CRUST_OPTIONS, DEAL_MENU, DRINK_MENU, PAYMENT_METHODS, PIZZA_MENU, SIZE_UPCHARGES, get_collection, search_knowledge
from rag_service import answer_shop_question
from language_support import detect_language
from order_flow import (
    get_session,
    handle_order_turn,
    is_order_start,
    is_side_question,
    prompt_for_field,
    ORDER_EVENTS,
    SESSIONS,
)
from storage import (
    count_orders,
    get_call_event,
    initialize_storage,
    list_active_sessions,
    list_call_events,
    list_order_events,
    save_call_event,
    save_order_event,
    save_session,
    update_order_status,
)

PAYMENT_PATTERN = re.compile(
    r"\b(cash\s+on\s+delivery|cod|cash|payment|payments|pay|paying|card|credit|debit)\b",
    re.IGNORECASE,
)


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    customer_name: str | None = None
    customer_phone: str | None = None
    language: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    sources: list[str]
    order: dict | None = None
    language: str = "en"


class WebsiteOrderRequest(BaseModel):
    customer_name: str = Field(min_length=2, max_length=100)
    phone: str = Field(min_length=7, max_length=30)
    flavor: str
    size: str
    quantity: int = Field(ge=1, le=20)
    fulfillment: str
    address: str | None = Field(default=None, max_length=300)


class OrderStatusUpdate(BaseModel):
    status: str


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1500)
    language: str = "en"


def _elevenlabs_settings() -> dict[str, str]:
    """Read voice credentials from the local .env so edits take effect without stale process values."""
    env_path = Path(__file__).resolve().parent / ".env"
    file_values = dotenv_values(env_path) if dotenv_values else {}
    return {
        name: str(file_values.get(name) or os.getenv(name, "")).strip()
        for name in ("ELEVENLABS_API_KEY", "ELEVENLABS_VOICE_ID", "ELEVENLABS_TTS_MODEL")
    }


ALLOWED_ORDER_STATUSES = {
    "Needs shop confirmation", "Confirmed", "Preparing", "Ready", "Completed", "Cancelled", "Demo only"
}


def _resolve_session_id(raw_session_id: str | None) -> str:
    if raw_session_id and raw_session_id.strip():
        return raw_session_id.strip()
    return uuid4().hex[:8]


def _twiml_gather(prompt: str, action: str = "/voice/turn", language: str = "en") -> Response:
    language = escape("ur-PK" if language == "ur" else os.getenv("VOICE_LANGUAGE", "en-US"))
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?><Response><Gather input="speech" '
        f'action="{escape(action)}" method="POST" language="{language}" '
        f'speechTimeout="auto"><Say language="{language}">{escape(prompt)}</Say></Gather>'
        '<Say>Sorry, I did not hear that. Goodbye.</Say><Hangup/></Response>'
    )
    return Response(content=xml, media_type="application/xml")


async def _check_twilio_signature(request: Request, form: dict[str, str]) -> None:
    """Verify Twilio webhooks when TWILIO_AUTH_TOKEN is configured."""
    token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    if not token:
        return
    signature = request.headers.get("X-Twilio-Signature", "")
    signed = str(request.url) + "".join(k + form[k] for k in sorted(form))
    expected = base64.b64encode(hmac.new(token.encode(), signed.encode(), hashlib.sha1).digest()).decode()
    if not hmac.compare_digest(signature, expected):
        raise HTTPException(status_code=403, detail="Invalid telephony webhook signature")


async def _voice_form(request: Request) -> dict[str, str]:
    raw = (await request.body()).decode("utf-8", errors="replace")
    return {key: values[-1] for key, values in parse_qs(raw, keep_blank_values=True).items()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_storage()
    # Make sure the ChromaDB knowledge base is initialized on startup
    get_collection()
    yield


app = FastAPI(
    title="Pizza AI Assistant",
    description="A beginner-friendly FastAPI backend using ChromaDB for pizza shop knowledge.",
    lifespan=lifespan,
)
CALL_EVENTS: list[dict[str, str]] = []


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(Path(__file__).parent / "dashboard.html")


@app.get("/", include_in_schema=False)
def customer_home():
    return FileResponse(Path(__file__).parent / "order.html")


@app.get("/order", include_in_schema=False)
def customer_order_page():
    return FileResponse(Path(__file__).parent / "order.html")


@app.get("/api/voice-config", include_in_schema=False)
def voice_config():
    settings = _elevenlabs_settings()
    return {
        "elevenlabs_enabled": bool(
            settings["ELEVENLABS_API_KEY"]
            and settings["ELEVENLABS_VOICE_ID"]
        )
    }


@app.post("/api/tts", include_in_schema=False)
def generate_assistant_speech(request: SpeechRequest):
    """Generate assistant audio with ElevenLabs; the API key stays on the server."""
    settings = _elevenlabs_settings()
    api_key = settings["ELEVENLABS_API_KEY"]
    voice_id = settings["ELEVENLABS_VOICE_ID"]
    if not api_key or not voice_id:
        raise HTTPException(status_code=503, detail="Set ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID in .env to enable natural speech.")
    language = "ur" if request.language == "ur" else "en"
    model_id = settings["ELEVENLABS_TTS_MODEL"] or "eleven_v3"
    payload = json.dumps({
        "text": request.text.strip(),
        "model_id": model_id,
        "language_code": language,
    }).encode("utf-8")
    elevenlabs_request = urllib.request.Request(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128",
        data=payload,
        headers={"xi-api-key": api_key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(elevenlabs_request, timeout=25) as response:
            audio_data = response.read(8 * 1024 * 1024)
    except urllib.error.HTTPError as exc:
        try:
            provider_error = json.loads(exc.read(4096).decode("utf-8", errors="replace"))
            provider_detail = provider_error.get("detail", provider_error)
            if isinstance(provider_detail, dict):
                provider_message = str(provider_detail.get("message") or provider_detail.get("code") or provider_detail.get("status") or "")
            elif isinstance(provider_detail, list):
                provider_message = "; ".join(
                    str(item.get("message") or item.get("msg") or item)
                    if isinstance(item, dict) else str(item)
                    for item in provider_detail
                )
            else:
                provider_message = str(provider_detail)
        except (ValueError, AttributeError, TypeError):
            provider_message = ""
        if exc.code == 402:
            raise HTTPException(
                status_code=402,
                detail=provider_message or "ElevenLabs requires available credits or payment for speech generation.",
            ) from exc
        if exc.code == 403:
            raise HTTPException(
                status_code=403,
                detail=provider_message or "ElevenLabs denied this voice or model. Check API key permissions and voice access.",
            ) from exc
        raise HTTPException(status_code=502, detail=provider_message or f"ElevenLabs could not generate speech (HTTP {exc.code}). Check your voice ID, model, and account access.") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HTTPException(status_code=502, detail="ElevenLabs speech service could not be reached.") from exc
    if not audio_data:
        raise HTTPException(status_code=502, detail="ElevenLabs returned an empty audio response.")
    return Response(content=audio_data, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/menu", include_in_schema=False)
def customer_menu():
    return {
        "shop": "Gojra Pizza",
        "currency": "PKR",
        "prices_are_demo": True,
        "items": [
            {"id": key, "name": item["name"], "description": item.get("description", "Demo menu item; confirm ingredients with the shop."), "sample_price_pkr": item["base_price"]}
            for key, item in PIZZA_MENU.items()
        ],
        "sizes": [{"id": key, "label": value["label"], "sample_upcharge_pkr": value["upcharge"]} for key, value in SIZE_UPCHARGES.items()],
        "crusts": [{"id": key, "label": value["label"], "sample_upcharge_pkr": value["upcharge"]} for key, value in CRUST_OPTIONS.items()],
        "drinks": [{"id": key, "name": value["name"], "sample_price_pkr": value["price"]} for key, value in DRINK_MENU.items()],
        "deals": [{"id": key, "name": value["name"], "sample_price_pkr": value["price"]} for key, value in DEAL_MENU.items()],
    }


@app.post("/api/orders", include_in_schema=False)
def create_website_order(request: WebsiteOrderRequest):
    flavor = request.flavor.strip().lower()
    size = request.size.strip().lower()
    fulfillment = request.fulfillment.strip().lower()
    if flavor not in PIZZA_MENU or size not in SIZE_UPCHARGES:
        raise HTTPException(status_code=400, detail="Please select an item and size from the menu.")
    if fulfillment not in ("delivery", "pickup"):
        raise HTTPException(status_code=400, detail="Choose delivery or pickup.")
    if len(re.sub(r"\D", "", request.phone)) < 7:
        raise HTTPException(status_code=400, detail="Please enter a valid phone number.")
    address = (request.address or "").strip()
    if fulfillment == "delivery" and len(address) < 5:
        raise HTTPException(status_code=400, detail="Please add your delivery address.")
    order_id = uuid4().hex[:8].upper()
    order = {
        "customer_name": request.customer_name.strip(),
        "phone": request.phone.strip(),
        "flavor": flavor,
        "size": size,
        "quantity": request.quantity,
        "fulfillment": fulfillment,
        "address": address if fulfillment == "delivery" else None,
    }
    event = save_order_event({
        "order_id": order_id,
        "session_id": "website-" + order_id,
        "order": order,
        "status": "Needs shop confirmation",
        "source": "Website",
        "shop_order_id": None,
    })
    ORDER_EVENTS.insert(0, event)
    return {"order_id": order_id, "status": "received", "message": "Your order request has been sent to the shop."}


@app.get("/api/dashboard", include_in_schema=False)
def dashboard_data():
    return {
        "active_orders": list_active_sessions(),
        "orders": list_order_events(100),
        "calls": list_call_events(20),
        "orders_today": count_orders(),
        "active_calls": sum(call.get("status") in {"Call received", "Taking order"} for call in list_call_events(100)),
        "api_connected": bool(os.getenv("ORDER_API_URL", "").strip()),
    }


@app.post("/api/dashboard/orders/{order_id}/status", include_in_schema=False)
def change_order_status(order_id: str, request: OrderStatusUpdate):
    if request.status not in ALLOWED_ORDER_STATUSES:
        raise HTTPException(status_code=400, detail="Unsupported order status.")
    event = update_order_status(order_id, request.status)
    if event is None:
        raise HTTPException(status_code=404, detail="Order not found.")
    for index, current in enumerate(ORDER_EVENTS):
        if current.get("order_id") == order_id:
            ORDER_EVENTS[index] = event
            break
    return {"ok": True, "order": event}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    user_message = request.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    session_id = _resolve_session_id(request.session_id)
    session = get_session(session_id)
    language = request.language if request.language in {"en", "ur"} else detect_language(user_message, session.get("language", "en"))
    session["language"] = language
    if request.customer_name and session_id.startswith("preview-"):
        session["customer_name"] = request.customer_name.strip()
    if request.customer_phone and session_id.startswith("preview-"):
        session["customer_phone"] = request.customer_phone.strip()
        session["order"]["phone"] = request.customer_phone.strip()
    assistant_confirmation = (
        session_id.startswith("preview-")
        and session["active"]
        and session["awaiting_field"] == "confirmation"
        and bool(re.search(r"\b(yes|yeah|yep|confirm|haan|han|ji|ok|okay|theek)\b|ہاں|جی ہاں|ٹھیک", user_message, re.I))
    )
    confirmed_details = dict(session["order"]) if assistant_confirmation else None
    customer_name = session.get("customer_name")
    customer_phone = session.get("customer_phone")

    # Handle payment questions separately (except while collecting address/phone text)
    collecting_contact = session["active"] and session["awaiting_field"] in ("address", "phone")
    if not collecting_contact and PAYMENT_PATTERN.search(user_message):
        if PAYMENT_METHODS:
            reply = (
                f"ادائیگی کے طریقے: {', '.join(PAYMENT_METHODS)}۔"
                if language == "ur" else f"Accepted payment methods: {', '.join(PAYMENT_METHODS)}."
            )
        else:
            reply = (
                "ادائیگی کے طریقوں کی تصدیق شدہ معلومات ابھی دکان کے لیے شامل نہیں کی گئی۔ براہِ کرم دکان سے تصدیق کریں۔"
                if language == "ur" else
                "Payment method information is not configured for this shop yet. Please confirm with the shop."
            )
        if session["active"] and session["awaiting_field"]:
            reply += "\n\n" + ("آپ کے آرڈر کے لیے: " if language == "ur" else "Continuing your order: ") + prompt_for_field(session["awaiting_field"], language, session["order"])
        return ChatResponse(session_id=session_id, reply=reply, sources=[], language=language)

    # Handle multi-turn order flow, while allowing mid-order shop questions
    if session["active"]:
        if is_side_question(user_message, session["awaiting_field"]):
            semantic_answer = answer_shop_question(user_message, language)
            if semantic_answer:
                reply = semantic_answer["reply"]
                reply += "\n\n" + ("آپ کے آرڈر کے لیے: " if language == "ur" else "Continuing your order: ") + prompt_for_field(session["awaiting_field"], language, session["order"])
                return ChatResponse(session_id=session_id, reply=reply, sources=semantic_answer["sources"], language=language)
            matches = search_knowledge(user_message, n_results=2)
            relevant = [m["text"] for m in matches if m["distance"] <= 0.82]
            if relevant:
                if language == "ur":
                    return ChatResponse(
                        session_id=session_id,
                        reply="معذرت، اس سوال کا قدرتی اردو جواب ابھی تیار نہیں ہو سکا۔ آپ آرڈر جاری رکھ سکتی ہیں:\n\n" + prompt_for_field(session["awaiting_field"], language, session["order"]),
                        sources=[],
                        language=language,
                    )
                answer = ("یہ معلومات ملیں:\n\n" if language == "ur" else "Here is what I found for you:\n\n") + "\n\n".join(relevant)
                answer += "\n\n" + ("آپ کے آرڈر کے لیے: " if language == "ur" else "Continuing your order: ") + prompt_for_field(session["awaiting_field"], language, session["order"])
                return ChatResponse(session_id=session_id, reply=answer, sources=relevant, language=language)
            unknown = (
                "معذرت، اس سوال کا تصدیق شدہ جواب میرے نوٹس میں نہیں ہے۔ آپ دکان سے پوچھ سکتی ہیں۔\n\nآپ کے آرڈر کے لیے: "
                if language == "ur" else
                "Sorry, I don't have a verified answer to that question in the shop notes. You can check with the shop.\n\nContinuing your order: "
            )
            return ChatResponse(
                session_id=session_id,
                reply=unknown + prompt_for_field(session["awaiting_field"], language, session["order"]),
                sources=[],
                language=language,
            )
        reply = handle_order_turn(session_id, user_message, language)
        order_preview = None
        if assistant_confirmation and "confirmed in local prototype" in reply.lower():
            event = next((item for item in ORDER_EVENTS if item.get("session_id") == session_id), None)
            if event and confirmed_details is not None:
                event["order"].update(confirmed_details)
                event["order"]["customer_name"] = customer_name
                event["order"]["phone"] = customer_phone or confirmed_details.get("phone")
                event["source"] = "Website Assistant"
                event["status"] = "Needs shop confirmation"
                event.setdefault("order_id", uuid4().hex[:8].upper())
                save_order_event(event)
                order_preview = {**event["order"], "order_id": event["order_id"], "status": event["status"]}
            reply = (
                f"شکریہ، {customer_name or 'آپ'}! آپ کی آرڈر درخواست Gojra Pizza ڈیش بورڈ پر پہنچ گئی ہے۔ "
                "دکان کی ٹیم اسے دیکھ کر تصدیق کے لیے آپ سے رابطہ کرے گی۔ ابھی آرڈر نہیں دیا گیا۔"
                if language == "ur" else
                f"Thanks, {customer_name or 'your order'}! Your order request has reached the Gojra Pizza dashboard. "
                "The shop team will review it and contact you to confirm. This is a request, not a placed order yet."
            )
        return ChatResponse(session_id=session_id, reply=reply, sources=[], order=order_preview, language=language)

    if is_order_start(user_message):
        reply = handle_order_turn(session_id, user_message, language)
        if session_id.startswith("preview-"):
            preview_session = get_session(session_id)
            if request.customer_name:
                preview_session["customer_name"] = request.customer_name.strip()
            if request.customer_phone:
                preview_session["customer_phone"] = request.customer_phone.strip()
                preview_session["order"]["phone"] = request.customer_phone.strip()
            save_session(session_id, preview_session)
        return ChatResponse(session_id=session_id, reply=reply, sources=[], language=language)

    semantic_answer = answer_shop_question(user_message, language)
    if semantic_answer:
        return ChatResponse(
            session_id=session_id,
            reply=semantic_answer["reply"],
            sources=semantic_answer["sources"],
            language=language,
        )

    matches = search_knowledge(user_message, n_results=2)
    # Filter out weak matches using ChromaDB cosine distance (lower is closer)
    relevant_matches = [m for m in matches if m["distance"] <= 0.82]
    sources = [m["text"] for m in relevant_matches]

    if language == "ur" and relevant_matches:
        return ChatResponse(
            session_id=session_id,
            reply="معذرت، اس سوال کا قدرتی اردو جواب ابھی تیار نہیں ہو سکا۔ دکان سے تصدیق کریں، یا مینو/آرڈر کے بارے میں پوچھیں۔",
            sources=[],
            language=language,
        )

    if not relevant_matches:
        unknown_reply = (
            "میں Gojra Pizza کی معلومات دینے والا اسسٹنٹ ہوں۔ اس سوال کی تصدیق شدہ معلومات میرے پاس نہیں، دکان سے پوچھ کر بتا سکتا ہوں۔"
            if language == "ur" else
            "I'm the Gojra Pizza assistant. I don't have verified information for that yet; please check with the shop."
        )
        return ChatResponse(
            session_id=session_id,
            reply=unknown_reply,
            sources=[],
            language=language,
        )

    reply = ("یہ معلومات ملیں:\n\n" if language == "ur" else "Here is what I found for you:\n\n") + "\n\n".join(sources)
    return ChatResponse(session_id=session_id, reply=reply, sources=sources, language=language)


@app.post("/voice/incoming", include_in_schema=True)
async def voice_incoming(request: Request):
    """Twilio-compatible webhook: configure this URL as the phone number's Voice URL."""
    form = await _voice_form(request)
    await _check_twilio_signature(request, form)
    sid = form.get("CallSid", "unknown")
    call_event = {"call_sid": sid, "caller": form.get("From", "Unknown"), "status": "Taking order"}
    CALL_EVENTS.insert(0, call_event)
    save_call_event(call_event)
    opening = handle_order_turn(sid, "I want to order a pizza")
    return _twiml_gather("Hello, welcome to Gojra Pizza. " + opening, language="en")


@app.post("/voice/turn", include_in_schema=True)
async def voice_turn(request: Request):
    """Process one recognized speech turn and ask the next order question."""
    form = await _voice_form(request)
    await _check_twilio_signature(request, form)
    session_id = form.get("CallSid", "").strip()
    speech = form.get("SpeechResult", "").strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="Missing CallSid")
    if not speech:
        return _twiml_gather("Sorry, I did not catch that. Please say your order again.")
    session = get_session(session_id)
    language = detect_language(speech, session.get("language", "en"))
    reply = handle_order_turn(session_id, speech, language)
    call_event = next((call for call in CALL_EVENTS if call["call_sid"] == session_id), None) or get_call_event(session_id)
    if call_event:
        if "accepted" in reply.lower():
            call_event["status"] = "Order confirmed"
        elif "cancelled" in reply.lower():
            call_event["status"] = "Cancelled"
        else:
            call_event["status"] = "Taking order"
        save_call_event(call_event)
    return _twiml_gather(reply, language=language)
