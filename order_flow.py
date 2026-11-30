import re
import os
from typing import Any

from knowledge_base import PIZZA_MENU, SIZE_UPCHARGES
from integrations import OrderApiError, submit_order
from language_support import detect_language

ORDER_START_PATTERN = re.compile(
    r"\b(order|ordering|buy|book|mangwana|mangwani|chahiye)\b",
    re.IGNORECASE,
)
CANCEL_PATTERN = re.compile(r"\b(cancel|stop|nevermind|never mind|reset|cancel karein)\b|\b(منسوخ|کینسل)\b", re.IGNORECASE)
YES_PATTERN = re.compile(r"\b(yes|yeah|yep|confirm|confirmed|haan|han|ji|ok|okay|theek)\b|ہاں|جی ہاں|ٹھیک", re.IGNORECASE)
NO_PATTERN = re.compile(r"\b(no|nope|nahi|nah|cancel)\b|نہیں|نہ", re.IGNORECASE)
QUESTION_PATTERN = re.compile(
    r"(\?|\b(what|when|where|how|which|do you|can you|kya|kitne|kitna|kahan|charges|fee|hours|timing|address|deals?|flavors?|menu|gluten|vegan)\b|کیا|کتنے|کتنا|کہاں|قیمت|ریٹ|اوقات|مینو)",
    re.IGNORECASE,
)

WORD_NUMBERS = {
    "one": 1,
    "ek": 1,
    "two": 2,
    "do": 2,
    "three": 3,
    "teen": 3,
    "four": 4,
    "char": 4,
    "five": 5,
    "paanch": 5,
    "ایک": 1,
    "دو": 2,
    "تین": 3,
    "چار": 4,
    "پانچ": 5,
}

FLAVOR_ALIASES = {
    "margherita": "margherita",
    "margarita": "margherita",
    "veggie": "veggie",
    "garden": "veggie",
    "pepperoni": "pepperoni",
    "bbq": "bbq chicken",
    "bbq chicken": "bbq chicken",
    "chicken": "bbq chicken",
    "مارگریٹا": "margherita",
    "ویجی": "veggie",
    "پیپرونی": "pepperoni",
    "بی بی کیو": "bbq chicken",
    "باربی کیو": "bbq chicken",
    "چکن": "bbq chicken",
}

# Local prototype in-memory storage keyed by session_id
SESSIONS: dict[str, dict[str, Any]] = {}
CONFIRMED_PROTOTYPE_ORDERS: dict[str, list[dict[str, Any]]] = {}
ORDER_EVENTS: list[dict[str, Any]] = []


def _new_session() -> dict[str, Any]:
    return {
        "active": False,
        "status": "idle",
        "language": "en",
        "awaiting_field": None,
        "order": {
            "flavor": None,
            "size": None,
            "quantity": None,
            "fulfillment": None,
            "address": None,
            "phone": None,
        },
    }


def get_session(session_id: str) -> dict[str, Any]:
    """Get or initialize the conversation state for a single session_id."""
    if session_id not in SESSIONS:
        SESSIONS[session_id] = _new_session()
    return SESSIONS[session_id]


def extract_flavor(text: str) -> str | None:
    lowered = text.lower()
    for alias, canonical in FLAVOR_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", lowered) if alias.isascii() else alias in lowered:
            return canonical
    return None


def extract_size(text: str) -> str | None:
    lowered = text.lower()
    for size_key in SIZE_UPCHARGES:
        if re.search(rf"\b{size_key}\b", lowered):
            return size_key
    for alias, canonical in {"small": ("سمال", "چھوٹا", "چھوٹی"), "medium": ("میڈیم", "درمیانہ", "درمیانی"), "large": ("لارج", "بڑا", "بڑی")}.items():
        if any(word in lowered for word in canonical):
            return alias
    return None


def extract_quantity(text: str) -> int | None:
    digit_match = re.search(r"\b(\d+)\b", text)
    if digit_match:
        qty = int(digit_match.group(1))
        return qty if qty > 0 else None
    lowered = text.lower()
    for word, number in WORD_NUMBERS.items():
        if re.search(rf"\b{word}\b", lowered):
            return number
    return None


def extract_fulfillment(text: str) -> str | None:
    lowered = text.lower()
    if re.search(r"\bdelivery\b", lowered):
        return "delivery"
    if re.search(r"\b(pickup|pick\s*-?\s*up|takeaway)\b", lowered):
        return "pickup"
    if any(word in lowered for word in ("ڈیلیوری", "گھر پر", "گھر پہنچا", "ہوم ڈیلیوری")):
        return "delivery"
    if any(word in lowered for word in ("پک اپ", "خود لے", "لے جانے", "خود لینے")):
        return "pickup"
    return None


def is_order_start(text: str) -> bool:
    return bool(ORDER_START_PATTERN.search(text) or re.search(r"(آرڈر|منگوانا|منگوائیں|پیزا چاہیے)", text))


def is_side_question(text: str, awaiting_field: str | None) -> bool:
    """Detect shop questions asked mid-order so Q&A still works without losing progress."""
    if awaiting_field in ("address", "phone"):
        return False
    return bool(QUESTION_PATTERN.search(text))


def _next_missing_field(order: dict[str, Any]) -> str | None:
    for field in ("flavor", "size", "quantity", "fulfillment"):
        if order[field] is None:
            return field
    if order["fulfillment"] == "delivery":
        if not order["address"]:
            return "address"
        if not order["phone"]:
            return "phone"
    return None


def prompt_for_field(field: str | None, language: str = "en") -> str:
    if language == "ur":
        prompts_ur = {
            "flavor": "آپ کون سا پیزا لینا چاہیں گے؟ Classic Margherita، Garden Veggie، Pepperoni Feast، یا BBQ Chicken؟",
            "size": "کون سا سائز چاہیے: Small 10-inch، Medium 12-inch، یا Large 16-inch؟",
            "quantity": "کتنے پیزا چاہییں؟ (1 سے 20)",
            "fulfillment": "آرڈر گھر پر منگوانا ہے یا خود لے جائیں گے؟ Delivery یا pickup بتائیں۔",
            "address": "براہِ کرم delivery کے لیے مکمل پتہ بتائیں۔",
            "phone": "دکان کے رابطے کے لیے اپنا فون نمبر بتائیں۔",
            "confirmation": "کیا آرڈر کی یہ تفصیل درست ہے؟ تصدیق کے لیے ہاں، منسوخ کرنے کے لیے نہیں کہیں۔",
        }
        return prompts_ur.get(field or "", "")
    prompts = {
        "flavor": (
            "Which pizza flavor would you like? "
            "(Classic Margherita, Garden Veggie, Pepperoni Feast, or BBQ Chicken)"
        ),
        "size": (
            "Which size would you like: Small 10-inch, Medium 12-inch (+$3), "
            "or Large 16-inch (+$6)?"
        ),
        "quantity": "How many pizzas would you like?",
        "fulfillment": "Would you like delivery or pickup?",
        "address": "Please share your delivery address.",
        "phone": "Please share your phone number for delivery.",
        "confirmation": "Please say 'yes' to confirm these order details or 'no' to cancel.",
    }
    return prompts.get(field or "", "")


def _calculate_order_pricing(order: dict[str, Any]) -> tuple[int, int, str]:
    pizza = PIZZA_MENU[order["flavor"]]
    size = SIZE_UPCHARGES[order["size"]]
    unit_price = pizza["base_price"] + size["upcharge"]
    total_price = order["quantity"] * unit_price
    breakdown = (
        f"${pizza['base_price']} base + ${size['upcharge']} {order['size']}"
        if size["upcharge"]
        else f"${pizza['base_price']} base"
    )
    return unit_price, total_price, breakdown


def format_order_summary(order: dict[str, Any], language: str = "en") -> str:
    pizza = PIZZA_MENU[order["flavor"]]
    size = SIZE_UPCHARGES[order["size"]]
    unit_price, total_price, breakdown = _calculate_order_pricing(order)

    if language == "ur":
        lines = [
            "آپ کے آرڈر کی تفصیل (ابھی دکان نے confirm نہیں کیا):",
            f"- پیزا: {order['quantity']} عدد {size['label']} {pizza['name']}",
            f"- نمونہ قیمت: ${unit_price} فی پیزا، کل ${total_price}",
            f"- طریقہ: {'گھر پر delivery' if order['fulfillment'] == 'delivery' else 'خود pickup'}",
        ]
        if order["fulfillment"] == "delivery":
            lines.append(f"- پتہ: {order['address']}")
            lines.append(f"- فون: {order['phone']}")
        lines.append("\nدرست ہو تو ہاں کہیں، منسوخ کرنے کے لیے نہیں کہیں۔")
    else:
        lines = [
            "Here is your order summary (not confirmed or placed yet):",
            f"- Item: {order['quantity']}x {size['label']} {pizza['name']}",
            f"- Estimated price (sample menu): ${unit_price} each ({breakdown}) = ${total_price} total",
            f"- Method: {order['fulfillment'].capitalize()}",
        ]
        if order["fulfillment"] == "delivery":
            lines.append(f"- Delivery address: {order['address']}")
            lines.append(f"- Phone number: {order['phone']}")
        lines.append("\nPlease reply 'yes' to confirm, or 'no' to cancel.")
    return "\n".join(lines)


def _apply_initial_details(order: dict[str, Any], message: str) -> None:
    if flavor := extract_flavor(message):
        order["flavor"] = flavor
    if size := extract_size(message):
        order["size"] = size
    if qty := extract_quantity(message):
        order["quantity"] = qty
    if fulfillment := extract_fulfillment(message):
        order["fulfillment"] = fulfillment


def _update_awaited_field(session: dict[str, Any], message: str) -> str | None:
    """Validate and save the field currently awaited; return an error prompt if invalid."""
    field = session["awaiting_field"]
    order = session["order"]
    language = session.get("language", "en")

    if field == "flavor":
        flavor = extract_flavor(message)
        if not flavor:
            return ("معذرت، ذائقہ سمجھ نہیں آیا۔ " if language == "ur" else "Sorry, I didn't catch the flavor. ") + prompt_for_field("flavor", language)
        order["flavor"] = flavor
        # Also capture size/quantity if user mentioned them together
        if order["size"] is None and (size := extract_size(message)):
            order["size"] = size
        if order["quantity"] is None and (qty := extract_quantity(message)):
            order["quantity"] = qty
        return None

    if field == "size":
        size = extract_size(message)
        if not size:
            return ("براہِ کرم Small، Medium یا Large چنیں۔ " if language == "ur" else "Please choose Small, Medium, or Large. ") + prompt_for_field("size", language)
        order["size"] = size
        return None

    if field == "quantity":
        qty = extract_quantity(message)
        if not qty or qty > 20:
            return "براہِ کرم 1 سے 20 تک تعداد بتائیں۔" if language == "ur" else "Please enter a valid pizza quantity between 1 and 20."
        order["quantity"] = qty
        return None

    if field == "fulfillment":
        fulfillment = extract_fulfillment(message)
        if not fulfillment:
            return "براہِ کرم delivery یا pickup کہیں۔" if language == "ur" else "Please reply with either 'delivery' or 'pickup'."
        order["fulfillment"] = fulfillment
        return None

    if field == "address":
        cleaned = message.strip()
        if len(cleaned) < 5 or NO_PATTERN.fullmatch(cleaned) or YES_PATTERN.fullmatch(cleaned):
            return "براہِ کرم گلی اور علاقے سمیت مکمل پتہ بتائیں۔" if language == "ur" else "Please share a complete delivery address (street/area details)."
        order["address"] = cleaned
        return None

    if field == "phone":
        digits = re.sub(r"\D", "", message)
        if len(digits) < 7:
            return "براہِ کرم درست فون نمبر بتائیں (کم از کم 7 ہندسے)۔" if language == "ur" else "Please enter a valid phone number (at least 7 digits)."
        order["phone"] = message.strip()
        return None

    return None


def _advance_or_summarize(session: dict[str, Any]) -> str:
    language = session.get("language", "en")
    next_field = _next_missing_field(session["order"])
    if next_field:
        session["status"] = "collecting"
        session["awaiting_field"] = next_field
        return prompt_for_field(next_field, language)

    session["status"] = "awaiting_confirmation"
    session["awaiting_field"] = "confirmation"
    return format_order_summary(session["order"], language)


def handle_order_turn(session_id: str, message: str, language: str | None = None) -> str:
    """Progress a multi-turn order conversation for the given session_id."""
    session = get_session(session_id)
    detected_language = language if language in {"en", "ur"} else detect_language(message, session.get("language", "en"))
    if not session["active"]:
        session["language"] = detected_language
    elif language in {"en", "ur"} or detected_language == "ur":
        session["language"] = detected_language

    if session["active"] and CANCEL_PATTERN.search(message) and session["awaiting_field"] != "address":
        SESSIONS[session_id] = _new_session()
        SESSIONS[session_id]["status"] = "cancelled"
        return "آرڈر منسوخ کر دیا گیا۔ نیا آرڈر دینا ہو تو بتائیں۔" if session.get("language") == "ur" else "Order cancelled. Let me know if you'd like to start a new order or ask a question."

    if not session["active"]:
        session = _new_session()
        session["active"] = True
        session["status"] = "collecting"
        _apply_initial_details(session["order"], message)
        SESSIONS[session_id] = session
        intro = "جی، میں آپ کا آرڈر لے لیتا ہوں۔\n\n" if session.get("language") == "ur" else "Sure, I can take your order.\n\n"
        return intro + _advance_or_summarize(session)

    if session["awaiting_field"] == "confirmation":
        if YES_PATTERN.search(message) and not NO_PATTERN.search(message):
            confirmed_order = dict(session["order"])
            try:
                # Browser assistant sessions are demos/order requests; never submit them
                # to a live shop API. Phone sessions can use the configured shop API.
                api_result = None if session_id.startswith("preview-") else submit_order(session_id, confirmed_order)
            except OrderApiError:
                return "I couldn't send your order to the shop right now. Your details are saved in this call; please try confirming again or call the shop directly."
            if api_result is None:
                # Browser preview sessions may place clearly labeled demo orders
                # without an external shop API; real calls still require the API.
                is_browser_preview = session_id.startswith("preview-")
                if not is_browser_preview and os.getenv("ALLOW_LOCAL_ORDER_CONFIRMATION", "").lower() != "true":
                    return "Your details are ready, but the shop order system isn't connected yet. Please call the shop directly to place this order."
                CONFIRMED_PROTOTYPE_ORDERS.setdefault(session_id, []).append(confirmed_order)
                ORDER_EVENTS.insert(0, {"session_id": session_id, "order": confirmed_order.copy(), "status": "Demo only", "shop_order_id": None})
                summary = format_order_summary(confirmed_order, session.get("language", "en")).replace(
                    "(not confirmed or placed yet)", "(confirmed in local prototype only)"
                )
                SESSIONS[session_id] = _new_session()
                SESSIONS[session_id]["status"] = "confirmed_prototype"
                return ("آپ کی آرڈر درخواست محفوظ ہو گئی ہے، مگر ابھی دکان کو نہیں بھیجی گئی۔\n\n" if session.get("language") == "ur" else "Your order details are confirmed in this local prototype only. No real order was placed.\n\n") + summary
            CONFIRMED_PROTOTYPE_ORDERS.setdefault(session_id, []).append(confirmed_order)
            ORDER_EVENTS.insert(0, {
                "session_id": session_id,
                "order": confirmed_order.copy(),
                "status": "Accepted",
                "shop_order_id": api_result.get("order_id") or api_result.get("id"),
            })
            summary = format_order_summary(confirmed_order, session.get("language", "en")).replace(
                "(not confirmed or placed yet)",
                "(accepted by the shop)",
            )
            SESSIONS[session_id] = _new_session()
            SESSIONS[session_id]["status"] = "confirmed_prototype"
            return ("دکان نے آپ کا آرڈر قبول کر لیا۔\n\n" if session.get("language") == "ur" else "The shop accepted your order.\n\n") + summary
        if NO_PATTERN.search(message):
            SESSIONS[session_id] = _new_session()
            SESSIONS[session_id]["status"] = "cancelled"
            return "ٹھیک ہے، آرڈر منسوخ کر دیا گیا ہے۔" if session.get("language") == "ur" else "Okay, I cancelled these order details. Nothing was placed or saved."
        return "تصدیق کے لیے ہاں، یا منسوخ کرنے کے لیے نہیں کہیں۔" if session.get("language") == "ur" else "Please say 'yes' to confirm these order details, or 'no' to cancel."

    validation_error = _update_awaited_field(session, message)
    if validation_error:
        return validation_error

    return _advance_or_summarize(session)
