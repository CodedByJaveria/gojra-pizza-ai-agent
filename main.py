import re
import base64
import hashlib
import hmac
import os
from urllib.parse import parse_qs
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4
from xml.sax.saxutils import escape

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from knowledge_base import PAYMENT_METHODS, PIZZA_MENU, SIZE_UPCHARGES, get_collection, search_knowledge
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


@app.get("/api/menu", include_in_schema=False)
def customer_menu():
    return {
        "shop": "Gojra Pizza",
        "items": [
            {"id": key, "name": item["name"], "description": item.get("description", "Freshly made to order")}
            for key, item in PIZZA_MENU.items()
        ],
        "sizes": [{"id": key, "label": value["label"]} for key, value in SIZE_UPCHARGES.items()],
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
    ORDER_EVENTS.insert(0, {
        "order_id": order_id,
        "session_id": "website-" + order_id,
        "order": order,
        "status": "Needs shop confirmation",
        "source": "Website",
        "shop_order_id": None,
    })
    return {"order_id": order_id, "status": "received", "message": "Your order request has been sent to the shop."}


@app.get("/api/dashboard", include_in_schema=False)
def dashboard_data():
    active = [
        {"session_id": sid, "awaiting": state.get("awaiting_field") or "in progress", "order": state.get("order", {})}
        for sid, state in SESSIONS.items() if state.get("active")
    ]
    return {
        "active_orders": active,
        "orders": ORDER_EVENTS[:100],
        "calls": CALL_EVENTS[:20],
        "orders_today": len(ORDER_EVENTS),
        "active_calls": sum(call.get("status") in {"Call received", "Taking order"} for call in CALL_EVENTS),
        "api_connected": bool(os.getenv("ORDER_API_URL", "").strip()),
    }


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
        reply = (
            f"Accepted payment methods: {', '.join(PAYMENT_METHODS)}."
            if PAYMENT_METHODS
            else (
                "Payment method information (including whether Cash on Delivery or card "
                "payments are accepted) is not available yet because payment methods are "
                "not configured for this shop."
            )
        )
        if session["active"] and session["awaiting_field"]:
            reply += "\n\nContinuing your order: " + prompt_for_field(session["awaiting_field"], language)
        return ChatResponse(session_id=session_id, reply=reply, sources=[], language=language)

    # Handle multi-turn order flow, while allowing mid-order shop questions
    if session["active"]:
        if is_side_question(user_message, session["awaiting_field"]):
            matches = search_knowledge(user_message, n_results=2)
            relevant = [m["text"] for m in matches if m["distance"] <= 0.82]
            if relevant:
                answer = "Here is what I found for you:\n\n" + "\n\n".join(relevant)
                answer += "\n\n" + ("آپ کے آرڈر کے لیے: " if language == "ur" else "Continuing your order: ") + prompt_for_field(session["awaiting_field"], language)
                return ChatResponse(session_id=session_id, reply=answer, sources=relevant, language=language)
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
        return ChatResponse(session_id=session_id, reply=reply, sources=[], language=language)

    matches = search_knowledge(user_message, n_results=2)
    # Filter out weak matches using ChromaDB cosine distance (lower is closer)
    relevant_matches = [m for m in matches if m["distance"] <= 0.82]
    sources = [m["text"] for m in relevant_matches]

    if not relevant_matches:
        unknown_reply = (
            "معذرت، اس کا جواب مینو کی معلومات میں نہیں ملا۔ پیزا، قیمت، سائز یا delivery کے بارے میں پوچھیں۔"
            if language == "ur" else
            "I'm the Tony's Slice House Pizza Assistant! I couldn't find an exact match for that in our pizza knowledge base. Try asking about our menu, prices, sizes, opening hours, delivery, deals, or dietary options."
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
    CALL_EVENTS.insert(0, {"call_sid": sid, "caller": form.get("From", "Unknown"), "status": "Taking order"})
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
    call_event = next((call for call in CALL_EVENTS if call["call_sid"] == session_id), None)
    if call_event:
        if "accepted" in reply.lower():
            call_event["status"] = "Order confirmed"
        elif "cancelled" in reply.lower():
            call_event["status"] = "Cancelled"
        else:
            call_event["status"] = "Taking order"
    return _twiml_gather(reply, language=language)
