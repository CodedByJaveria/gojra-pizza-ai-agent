import re
import os
from typing import Any

from knowledge_base import CRUST_OPTIONS, DEAL_MENU, DRINK_MENU, PIZZA_MENU, SIZE_UPCHARGES
from integrations import OrderApiError, submit_order
from language_support import detect_language
from storage import load_session, save_session, save_order_event
from order_nlu import parse_order_message

ORDER_START_PATTERN = re.compile(
    r"\b(order|ordering|buy|book|mangwana|mangwani|chahiye)\b",
    re.IGNORECASE,
)
CANCEL_PATTERN = re.compile(r"\b(cancel|stop|nevermind|never mind|reset|cancel karein)\b|\b(منسوخ|کینسل)\b", re.IGNORECASE)
YES_PATTERN = re.compile(r"\b(yes|yeah|yep|confirm|confirmed|haan|han|ji|ok|okay|theek)\b|ہاں|جی ہاں|ٹھیک", re.IGNORECASE)
NO_PATTERN = re.compile(r"\b(no|nope|nahi|nah|cancel)\b|نہیں|نہ", re.IGNORECASE)
QUESTION_PATTERN = re.compile(
    r"(\?|\b(what|when|where|how|which|do you|can you|kya|kitne|kitna|kahan|kon|konse|konsi|kaun|available|availability|price|charges|fee|hours|timing|address|deals?|flavors?|menu|gluten|vegan)\b|کیا|کون|کونسا|کونسی|کونسے|دستیاب|ذائقہ|کتنے|کتنا|کہاں|قیمت|ریٹ|اوقات|مینو)",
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
            "items": [],
            "drinks": [],
            "deals": [],
            "extras_collected": False,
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
    saved = load_session(session_id)
    if saved is not None:
        SESSIONS[session_id] = saved
    elif session_id not in SESSIONS:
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


def extract_order_items(text: str) -> list[dict[str, Any]]:
    """Read one or more pizza lines, e.g. '1 large pepperoni and 1 veggie'."""
    pieces = re.split(r"\s+(?:and|plus|اور)\s+|[,،;]", text, flags=re.IGNORECASE)
    items = []
    for piece in pieces:
        flavor = extract_flavor(piece)
        if not flavor:
            continue
        items.append({
            "flavor": flavor,
            "size": extract_size(piece),
            "quantity": extract_quantity(piece),
            "crust": extract_crust(piece),
        })
    return items


def extract_crust(text: str) -> str | None:
    lowered = text.lower()
    aliases = {
        "classic": ("classic", "regular", "کلاسک", "سادہ"),
        "thin": ("thin", "thin crust", "پتلا", "تھن"),
        "stuffed": ("stuffed", "stuffed crust", "اسٹفڈ"),
    }
    for crust, words in aliases.items():
        if any(word in lowered for word in words):
            return crust
    return None


def extract_cart_extras(text: str, parsed: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    drinks: dict[str, int] = {}
    parsed_drinks = (parsed or {}).get("drinks", [])
    for drink in parsed_drinks:
        name = drink.get("name")
        qty = drink.get("quantity", 1)
        if name in DRINK_MENU and isinstance(qty, int) and 1 <= qty <= 20:
            drinks[name] = drinks.get(name, 0) + qty
    if not parsed_drinks:
        for match in re.finditer(r"(?:(\d+|one|two|three|ek|do|teen)\s+)?(cola|coke|water|pani|پانی)", text, re.I):
            raw_qty, raw_name = match.groups()
            qty = int(raw_qty) if raw_qty and raw_qty.isdigit() else WORD_NUMBERS.get(raw_qty.lower(), 1) if raw_qty else 1
            name = "water" if raw_name.lower() in {"water", "pani", "پانی"} else "cola"
            if 1 <= qty <= 20:
                drinks[name] = drinks.get(name, 0) + qty
    deals = [deal for deal in (parsed or {}).get("deals", []) if deal in DEAL_MENU]
    if re.search(r"\b(family\s*(bundle|deal|combo))\b|فیملی\s*(ڈیل|بنڈل)", text, re.I):
        if "family_bundle" not in deals:
            deals.append("family_bundle")
    return ([{"name": name, "quantity": qty} for name, qty in drinks.items()], deals)


def _sync_legacy_order_fields(order: dict[str, Any]) -> None:
    """Keep the old single-item keys in sync for the existing dashboard/API."""
    items = order.get("items", [])
    if items:
        order["flavor"] = items[0].get("flavor")
        order["size"] = items[0].get("size")
        order["quantity"] = items[0].get("quantity")
    else:
        order["flavor"] = order.get("flavor")
        order["size"] = order.get("size")
        order["quantity"] = order.get("quantity")


def _order_items(order: dict[str, Any]) -> list[dict[str, Any]]:
    items = order.get("items") or []
    if items:
        return items
    if order.get("flavor"):
        return [{"flavor": order["flavor"], "size": order.get("size"), "quantity": order.get("quantity") or 1, "crust": None}]
    return []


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
    items = _order_items(order)
    if not items:
        return "flavor"
    for index, item in enumerate(items):
        if not item.get("size"):
            return f"size:{index}"
        if not item.get("crust"):
            return f"crust:{index}"
        if not item.get("quantity"):
            return f"quantity:{index}"
    if not order.get("extras_collected"):
        return "extras"
    if not order.get("fulfillment"):
        return "fulfillment"
    if order["fulfillment"] == "delivery":
        if not order["address"]:
            return "address"
    # Collect a callback number after the customer has finished choosing items,
    # regardless of whether the order is delivery or pickup.
    if not order.get("phone"):
        return "phone"
    return None


def prompt_for_field(field: str | None, language: str = "en", order: dict[str, Any] | None = None) -> str:
    item_index = None
    base_field = field or ""
    if ":" in base_field:
        base_field, raw_index = base_field.split(":", maxsplit=1)
        item_index = int(raw_index) if raw_index.isdigit() else None
    item_label = ""
    if item_index is not None and order is not None:
        items = _order_items(order)
        if item_index < len(items):
            item_label = items[item_index].get("flavor", "")
    if language == "ur":
        prompts_ur = {
            "flavor": "آپ کون سا پیزا لینا چاہیں گے؟ Classic Margherita، Garden Veggie، Pepperoni Feast، یا BBQ Chicken؟ آپ ایک سے زیادہ بھی بتا سکتے ہیں۔",
            "size": f"{item_label or 'اس پیزا'} کا سائز کیا ہو: Small 8-inch، Medium 10-inch (+Rs 300 demo)، یا Large 12-inch (+Rs 600 demo)؟",
            "crust": f"{item_label or 'اس پیزا'} کے لیے کون سی demo crust چاہیے: Classic، Thin یا Stuffed (+Rs 250)؟",
            "quantity": f"{item_label or 'اس پیزا'} کے کتنے چاہییں؟ (1 سے 20)",
            "extras": "کیا demo menu سے کوئی drink یا Family Bundle شامل کرنا ہے؟ Cola 500 ml Rs 120، Water 500 ml Rs 70، یا 2 Medium pizzas + 1 Cola والا Family Bundle Rs 1600۔ کچھ نہیں تو 'نہیں' کہیں۔ یہ سب sample prices ہیں۔",
            "fulfillment": "آرڈر گھر پر منگوانا ہے یا خود لے جائیں گے؟ Delivery یا pickup بتائیں۔",
            "address": "براہِ کرم delivery کے لیے مکمل پتہ بتائیں۔",
            "phone": "آرڈر کی تفصیل مکمل ہے۔ اب تصدیق کے لیے اپنا فون نمبر بتائیں۔",
            "confirmation": "کیا آرڈر کی یہ تفصیل درست ہے؟ تصدیق کے لیے ہاں، منسوخ کرنے کے لیے نہیں کہیں۔",
        }
        return prompts_ur.get(base_field, "")
    prompts = {
        "flavor": (
            "Which pizza flavor would you like? You can list more than one. "
            "(Classic Margherita, Garden Veggie, Pepperoni Feast, or BBQ Chicken)"
        ),
        "size": f"What size for {item_label or 'this pizza'}: Small 8-inch, Medium 10-inch (+Rs 300 demo), or Large 12-inch (+Rs 600 demo)?",
        "crust": f"Which demo crust for {item_label or 'this pizza'}: Classic, Thin, or Stuffed (+Rs 250)?",
        "quantity": f"How many {item_label or 'of this pizza'} would you like?",
        "extras": "Would you like any demo extras? Cola 500 ml (Rs 120), Water 500 ml (Rs 70), or the Family Bundle (2 medium pizzas + 1 cola, Rs 1600). Reply 'no' to skip. Prices are samples.",
        "fulfillment": "Would you like delivery or pickup?",
        "address": "Please share your delivery address.",
        "phone": "Your order details are ready. Please share your phone number so the shop can confirm it.",
        "confirmation": "Please say 'yes' to confirm these order details or 'no' to cancel.",
    }
    return prompts.get(base_field, "")


def _calculate_order_pricing(order: dict[str, Any]) -> tuple[int, int, str]:
    pizza = PIZZA_MENU[order["flavor"]]
    size = SIZE_UPCHARGES[order["size"]]
    crust = CRUST_OPTIONS.get(order.get("crust") or "classic", CRUST_OPTIONS["classic"])
    unit_price = pizza["base_price"] + size["upcharge"] + crust["upcharge"]
    total_price = order["quantity"] * unit_price
    breakdown = (
        f"Rs {pizza['base_price']} base + Rs {size['upcharge']} {order['size']}"
        if size["upcharge"]
        else f"Rs {pizza['base_price']} base"
    )
    if crust["upcharge"]:
        breakdown += f" + Rs {crust['upcharge']} {crust['label']}"
    return unit_price, total_price, breakdown


def format_order_summary(order: dict[str, Any], language: str = "en") -> str:
    items = _order_items(order)
    item_rows = []
    total_price = 0
    for item in items:
        pizza = PIZZA_MENU[item["flavor"]]
        size = SIZE_UPCHARGES[item["size"]]
        crust = CRUST_OPTIONS.get(item.get("crust") or "classic", CRUST_OPTIONS["classic"])
        quantity = item.get("quantity") or 1
        unit_price = pizza["base_price"] + size["upcharge"] + crust["upcharge"]
        total_price += quantity * unit_price
        item_rows.append((item, pizza, size, crust, quantity, unit_price))
    drink_rows = []
    for drink in order.get("drinks", []):
        if drink.get("name") in DRINK_MENU:
            product = DRINK_MENU[drink["name"]]
            qty = drink.get("quantity", 1)
            drink_rows.append((product, qty))
            total_price += product["price"] * qty
    deal_rows = [DEAL_MENU[deal] for deal in order.get("deals", []) if deal in DEAL_MENU]
    total_price += sum(deal["price"] for deal in deal_rows)

    if language == "ur":
        lines = [
            "آپ کے آرڈر کی تفصیل (ابھی دکان نے confirm نہیں کیا):",
            *[f"- پیزا: {quantity} عدد {size['label']} {pizza['name']} ({crust['label']}) — demo Rs {unit_price} فی عدد" for item, pizza, size, crust, quantity, unit_price in item_rows],
            *[f"- Drink: {qty} عدد {product['name']} — demo Rs {product['price']} فی عدد" for product, qty in drink_rows],
            *[f"- Deal: {deal['name']} — demo Rs {deal['price']}" for deal in deal_rows],
            f"- Demo اندازاً کل (PKR، دکان verify کرے): Rs {total_price}",
            f"- طریقہ: {'گھر پر delivery' if order['fulfillment'] == 'delivery' else 'خود pickup'}",
        ]
        if order["fulfillment"] == "delivery":
            lines.append(f"- پتہ: {order['address']}")
            lines.append(f"- فون: {order['phone']}")
        lines.append("\nدرست ہو تو ہاں کہیں، منسوخ کرنے کے لیے نہیں کہیں۔")
    else:
        lines = [
            "Here is your order summary (not confirmed or placed yet):",
            *[f"- Pizza: {quantity}× {size['label']} {pizza['name']} ({crust['label']}) · demo Rs {unit_price} each" for item, pizza, size, crust, quantity, unit_price in item_rows],
            *[f"- Drink: {qty}× {product['name']} · demo Rs {product['price']} each" for product, qty in drink_rows],
            *[f"- Deal: {deal['name']} · demo Rs {deal['price']}" for deal in deal_rows],
            f"- Demo estimate only (PKR; shop must verify): Rs {total_price} total",
            f"- Method: {order['fulfillment'].capitalize()}",
        ]
        if order["fulfillment"] == "delivery":
            lines.append(f"- Delivery address: {order['address']}")
            lines.append(f"- Phone number: {order['phone']}")
        lines.append("\nPlease reply 'yes' to confirm, or 'no' to cancel.")
    return "\n".join(lines)


def _apply_initial_details(order: dict[str, Any], message: str) -> None:
    parsed = parse_order_message(message) or {}
    items = [
        {
            "flavor": item.get("flavor"),
            "size": item.get("size"),
            "quantity": item.get("quantity"),
            "crust": item.get("crust"),
        }
        for item in parsed.get("items", [])
        if item.get("flavor") in PIZZA_MENU
    ] or extract_order_items(message)
    if items:
        order["items"] = items
        _sync_legacy_order_fields(order)
    drinks, deals = extract_cart_extras(message, parsed)
    if drinks or deals:
        order["drinks"] = drinks
        order["deals"] = deals
        order["extras_collected"] = True
    if fulfillment := (parsed.get("fulfillment") or extract_fulfillment(message)):
        order["fulfillment"] = fulfillment
    if parsed.get("address"):
        order["address"] = str(parsed["address"])[:300]
    if parsed.get("phone"):
        digits = re.sub(r"\D", "", str(parsed["phone"]))
        if len(digits) >= 7:
            order["phone"] = str(parsed["phone"])[:30]


def _apply_item_correction(session: dict[str, Any], message: str, parsed: dict[str, Any] | None = None) -> bool:
    """Apply natural corrections such as 'make it 2 large instead' to the current item."""
    if session.get("awaiting_field") == "confirmation" and parsed is None:
        return False
    if parsed is None:
        parsed = parse_order_message(message)
    if not (
        re.search(r"\b(instead|actually|change|make it|rather|replace)\b|بدل|کر دیں|کر دو", message, re.I)
        or (parsed and parsed.get("correction"))
    ):
        return False
    order = session["order"]
    items = _order_items(order)
    if not items:
        return False
    field = session.get("awaiting_field") or ""
    index = int(field.split(":", 1)[1]) if ":" in field and field.split(":", 1)[1].isdigit() else len(items) - 1
    index = min(index, len(items) - 1)
    changed = False
    if size := extract_size(message):
        items[index]["size"] = size
        changed = True
    if quantity := extract_quantity(message):
        if quantity <= 20:
            items[index]["quantity"] = quantity
            changed = True
    if flavor := extract_flavor(message):
        items[index]["flavor"] = flavor
        changed = True
    if parsed and parsed.get("correction") and parsed.get("items"):
        candidate = next((x for x in parsed["items"] if x.get("flavor") in PIZZA_MENU), parsed["items"][0])
        for key in ("flavor", "size", "quantity", "crust"):
            value = candidate.get(key)
            if value is not None and (key != "quantity" or 1 <= value <= 20):
                items[index][key] = value
                changed = True
    if changed:
        order["items"] = items
        _sync_legacy_order_fields(order)
    return changed


def _update_awaited_field(session: dict[str, Any], message: str, parsed: dict[str, Any] | None = None) -> str | None:
    """Validate and save the field currently awaited; return an error prompt if invalid."""
    field = session["awaiting_field"]
    order = session["order"]
    language = session.get("language", "en")
    parsed = parsed or {}

    if field == "flavor":
        parsed_items = [x for x in parsed.get("items", []) if x.get("flavor") in PIZZA_MENU]
        flavor = extract_flavor(message) or (parsed_items[0]["flavor"] if parsed_items else None)
        if not flavor:
            return ("معذرت، ذائقہ سمجھ نہیں آیا۔ " if language == "ur" else "Sorry, I didn't catch the flavor. ") + prompt_for_field("flavor", language, order)
        order["items"] = [
            {"flavor": x.get("flavor"), "size": x.get("size"), "quantity": x.get("quantity"), "crust": x.get("crust")}
            for x in parsed_items
        ] or extract_order_items(message)
        _sync_legacy_order_fields(order)
        return None

    base_field, _, index_text = field.partition(":")
    item_index = int(index_text) if index_text.isdigit() else 0
    items = _order_items(order)
    if base_field == "size":
        size = extract_size(message)
        if not size and parsed.get("items"):
            size = parsed["items"][0].get("size")
        if not size:
            return ("براہِ کرم Small، Medium یا Large چنیں۔ " if language == "ur" else "Please choose Small, Medium, or Large. ") + prompt_for_field(field, language, order)
        if item_index < len(items):
            items[item_index]["size"] = size
        order["items"] = items
        _sync_legacy_order_fields(order)
        return None

    if base_field == "crust":
        crust = extract_crust(message)
        if not crust and parsed.get("items"):
            crust = parsed["items"][0].get("crust")
        if not crust:
            return "براہِ کرم Classic، Thin یا Stuffed crust چنیں۔" if language == "ur" else "Please choose Classic, Thin, or Stuffed crust."
        if item_index < len(items):
            items[item_index]["crust"] = crust
        order["items"] = items
        _sync_legacy_order_fields(order)
        return None

    if base_field == "quantity":
        qty = extract_quantity(message)
        if not qty and parsed.get("items"):
            qty = parsed["items"][0].get("quantity")
        if not qty or qty > 20:
            return "براہِ کرم 1 سے 20 تک تعداد بتائیں۔" if language == "ur" else "Please enter a valid pizza quantity between 1 and 20."
        if item_index < len(items):
            items[item_index]["quantity"] = qty
        order["items"] = items
        _sync_legacy_order_fields(order)
        return None

    if field == "fulfillment":
        fulfillment = parsed.get("fulfillment") or extract_fulfillment(message)
        if not fulfillment:
            return "براہِ کرم delivery یا pickup کہیں۔" if language == "ur" else "Please reply with either 'delivery' or 'pickup'."
        order["fulfillment"] = fulfillment
        return None

    if field == "extras":
        drinks, deals = extract_cart_extras(message, parsed)
        if not drinks and not deals and not (NO_PATTERN.search(message) or re.search(r"\b(skip|none|nothing|no thanks)\b|نہیں|کچھ نہیں", message, re.I)):
            return prompt_for_field("extras", language, order)
        order["drinks"] = drinks
        order["deals"] = deals
        order["extras_collected"] = True
        return None

    if field == "address":
        cleaned = str(parsed.get("address") or message).strip()
        if len(cleaned) < 5 or NO_PATTERN.fullmatch(cleaned) or YES_PATTERN.fullmatch(cleaned):
            return "براہِ کرم گلی اور علاقے سمیت مکمل پتہ بتائیں۔" if language == "ur" else "Please share a complete delivery address (street/area details)."
        order["address"] = cleaned
        return None

    if field == "phone":
        phone = str(parsed.get("phone") or message).strip()
        digits = re.sub(r"\D", "", phone)
        if len(digits) < 7:
            return "براہِ کرم درست فون نمبر بتائیں (کم از کم 7 ہندسے)۔" if language == "ur" else "Please enter a valid phone number (at least 7 digits)."
        order["phone"] = phone
        return None

    return None


def _advance_or_summarize(session: dict[str, Any]) -> str:
    language = session.get("language", "en")
    next_field = _next_missing_field(session["order"])
    if next_field:
        session["status"] = "collecting"
        session["awaiting_field"] = next_field
        return prompt_for_field(next_field, language, session["order"])

    session["status"] = "awaiting_confirmation"
    session["awaiting_field"] = "confirmation"
    return format_order_summary(session["order"], language)


def _handle_order_turn(session_id: str, message: str, language: str | None = None) -> str:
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

    parsed_update = (
        parse_order_message(message)
        if session["active"] and session.get("awaiting_field") != "confirmation"
        else None
    )
    if session["active"] and _apply_item_correction(session, message, parsed_update):
        return _advance_or_summarize(session)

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
                return (
                    "آپ کا آرڈر دکان کو نہیں بھیجا جا سکا۔ تفصیلات محفوظ ہیں؛ دوبارہ تصدیق کریں یا دکان سے براہِ راست رابطہ کریں۔"
                    if session.get("language") == "ur" else
                    "I couldn't send your order to the shop right now. Your details are saved in this call; please try confirming again or call the shop directly."
                )
            if api_result is None:
                # Browser preview sessions may place clearly labeled demo orders
                # without an external shop API; real calls still require the API.
                is_browser_preview = session_id.startswith("preview-")
                if not is_browser_preview and os.getenv("ALLOW_LOCAL_ORDER_CONFIRMATION", "").lower() != "true":
                    return (
                        "آپ کی تفصیلات تیار ہیں، مگر دکان کا آرڈر سسٹم ابھی منسلک نہیں۔ آرڈر دینے کے لیے دکان سے براہِ راست رابطہ کریں۔"
                        if session.get("language") == "ur" else
                        "Your details are ready, but the shop order system isn't connected yet. Please call the shop directly to place this order."
                    )
                CONFIRMED_PROTOTYPE_ORDERS.setdefault(session_id, []).append(confirmed_order)
                event = save_order_event({"session_id": session_id, "order": confirmed_order.copy(), "status": "Demo only", "shop_order_id": None})
                ORDER_EVENTS.insert(0, event)
                summary = format_order_summary(confirmed_order, session.get("language", "en")).replace(
                    "(not confirmed or placed yet)", "(confirmed in local prototype only)"
                )
                SESSIONS[session_id] = _new_session()
                SESSIONS[session_id]["status"] = "confirmed_prototype"
                return ("آپ کی آرڈر درخواست محفوظ ہو گئی ہے، مگر ابھی دکان کو نہیں بھیجی گئی۔\n\n" if session.get("language") == "ur" else "Your order details are confirmed in this local prototype only. No real order was placed.\n\n") + summary
            CONFIRMED_PROTOTYPE_ORDERS.setdefault(session_id, []).append(confirmed_order)
            event = save_order_event({
                "session_id": session_id,
                "order": confirmed_order.copy(),
                "status": "Accepted",
                "shop_order_id": api_result.get("order_id") or api_result.get("id"),
            })
            ORDER_EVENTS.insert(0, event)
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

    validation_error = _update_awaited_field(session, message, parsed_update)
    if validation_error:
        return validation_error

    return _advance_or_summarize(session)


def handle_order_turn(session_id: str, message: str, language: str | None = None) -> str:
    """Handle one turn and persist its updated state for restarts/workers."""
    try:
        return _handle_order_turn(session_id, message, language)
    finally:
        state = SESSIONS.get(session_id)
        if state is not None:
            save_session(session_id, state)
