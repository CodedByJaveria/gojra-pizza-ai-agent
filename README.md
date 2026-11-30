# Pizza AI Assistant

A beginner-friendly FastAPI backend powered by ChromaDB using local embeddings. It includes a Twilio-compatible phone webhook and a configurable shop order API connector.

## Files

- `knowledge_base.py` — Initializes a local ChromaDB database (`./chroma_db`), loads sample pizza shop data, and searches it.
- `order_flow.py` — Manages per-`session_id` multi-turn order details collection (local prototype only).
- `main.py` — FastAPI app exposing `POST /chat` and Twilio-compatible `POST /voice/incoming` and `/voice/turn`.
- `integrations.py` — Sends confirmed orders to your shop API when configured.
- `test_chat.py` — Automated `unittest` tests for Q&A and multi-turn order collection.
- `requirements.txt` — Python dependencies.

## Run the Server

```bash
python -m uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/` for the Gojra Pizza customer website, where visitors can order through text or browser microphone. Open `http://127.0.0.1:8000/dashboard` for the shop dashboard. Confirmed website assistant requests appear there with customer contact details and a “Needs shop confirmation” status; a staff member must confirm them. The browser microphone is not a telephone call. `/docs` is the developer API reference.

## Connect phone calls and your shop API

1. Deploy this app on a public HTTPS host. Set `TWILIO_AUTH_TOKEN` to the Auth Token from your Twilio account (signature checks are skipped when this is unset). Optionally set `VOICE_LANGUAGE` to a speech language supported by your telephony provider; it defaults to `en-US`.
2. In the Twilio phone number voice settings, set the incoming call webhook to `https://YOUR-HOST/voice/incoming` using HTTP POST. The app returns TwiML and uses `CallSid` to keep the order conversation together. Your provider must support Twilio-compatible voice webhooks and speech recognition.
3. Set `ORDER_API_URL` to your shop system's order creation endpoint. On the caller's “yes” confirmation, the app POSTs JSON shaped like `{"session_id":"...","order":{"flavor":"...","size":"...","quantity":2,"fulfillment":"pickup","address":null,"phone":null}}`. Set `ORDER_API_TOKEN` if the API accepts a Bearer token. The request also includes an `Idempotency-Key` header.
4. The shop API should return a 2xx response only when it accepts the order. If it is not configured, the caller is told the order system is disconnected; the app does not claim a real order was placed. The sample menu and prices in `knowledge_base.py` should be replaced with your real shop's data before taking live orders.

Website assistant orders are saved in this running app's memory. They are visible to the dashboard while the server stays running; set up persistent storage and dashboard access control before making the site public. Prices are not shown because the shop's real prices have not been provided. Requests are not automatically sent to the external order API or used to place a phone call. Real incoming phone calls still require a telephony provider and a publicly hosted HTTPS app.

Keep API tokens in environment variables, use HTTPS, and configure the telephony provider's webhook signature token before exposing the server publicly. Conversation state is currently in memory, so use a persistent store before running multiple server workers or relying on calls surviving a restart.

## Run Tests

```bash
python -m unittest test_chat.py -v
```

## Test `POST /chat`

Open `http://127.0.0.1:8000/docs` in your browser, or run:

```bash
curl -X POST "http://127.0.0.1:8000/chat" -H "Content-Type: application/json" -d "{\"session_id\": \"demo-1\", \"message\": \"What are your opening hours?\"}"
```
