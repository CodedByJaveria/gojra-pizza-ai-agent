# Gojra Pizza AI Assistant

FastAPI prototype for a customer ordering assistant and a protected staff dashboard. Customers use the website chat or browser microphone; phone calls work only after a compatible telephony provider is connected.

## Start it locally

1. In PowerShell, open this project folder and activate its virtual environment if you have one.
2. Install packages with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env`. Put a **new** Gemini key in `GOOGLE_API_KEY`, and set your own `DASHBOARD_USERNAME` and a long `DASHBOARD_PASSWORD`.
4. Start with `python -m uvicorn main:app --reload`.
5. Open `http://127.0.0.1:8000/` for the customer website. Open `http://127.0.0.1:8000/dashboard` for the staff view; enter the dashboard username/password when the browser asks.

The Gemini key previously pasted in chat should be revoked/rotated in Google AI Studio. Keep the replacement in `.env`; never paste it into source code or commit `.env`.

## What each main file does

- `main.py` — FastAPI routes for website chat, menu, protected dashboard, order status updates, and Twilio-compatible voice webhooks.
- `order_flow.py` — Collects multiple pizzas, size, crust, quantity, demo drinks/deals, pickup/delivery, contact details, and confirmation. Gemini extraction is attempted first when configured; simple rules remain as a fallback.
- `order_nlu.py` — Asks Gemini to convert a customer's English, Urdu, or Roman Urdu order sentence into structured item details. It does not decide a price or submit an order.
- `rag_service.py` — LangChain retrieval-augmented generation (RAG): embeds shop notes with Gemini embeddings, retrieves relevant notes from Chroma, and asks Gemini for a short answer grounded in those notes.
- `knowledge_base.py` — Menu and shop notes plus the existing local Chroma collection with offline hashing embeddings.
- `storage.py` — SQLite persistence for sessions, order requests, and call activity in `pizza_assistant.sqlite3`.
- `integrations.py` — Sends a confirmed phone order to an external order API only when `ORDER_API_URL` is configured.
- `order.html` — Customer-facing menu, language choice, text chat, browser microphone and order receipt.
- `/api/tts` in `main.py` — Generates natural ElevenLabs audio for browser assistant replies through the Text to Speech API. The API key stays on the server; browser code receives only audio bytes.
- `dashboard.html` — Recent order requests, call activity, and staff status controls.
- `.env.example` — Safe template for local secrets/settings; copy it to `.env` and edit the local copy.

## Gemini and vector search

When `GOOGLE_API_KEY` is set, `rag_service.py` uses `GEMINI_EMBEDDING_MODEL` (default `gemini-embedding-001`) to vectorize shop notes into the `pizza_knowledge_semantic_v1` Chroma collection. For a question, it retrieves the closest notes and `GEMINI_CHAT_MODEL` (default `gemini-3.5-flash-lite`) writes a same-language answer based on those notes. `order_nlu.py` uses the same chat model to parse natural order wording. If the key, network, or Gemini request is unavailable, shop Q&A falls back to the local Chroma search and order parsing falls back to rules.

For natural website speech, add `ELEVENLABS_API_KEY` and an Urdu-capable `ELEVENLABS_VOICE_ID` to `.env`. The customer page sends the assistant reply and selected language (`ur`/`en`) to `/api/tts`; the backend calls ElevenLabs Text to Speech with `eleven_v3` and returns MP3 audio. If ElevenLabs is not configured or fails, browser speech synthesis remains the fallback. The RAG prompt is also told explicitly to answer fully in Urdu script when Urdu is selected. Choose a voice trained for Urdu for the best pronunciation.

There are two Chroma collections: the original offline lexical collection (`pizza_knowledge`) and the Gemini-embedded semantic collection (`pizza_knowledge_semantic_v1`). Both persist under `chroma_db/`. SQLite records persist separately in `pizza_assistant.sqlite3`.

## Demo data and real orders

The pizza names, sizes, crust choices, drink prices, deal, and PKR totals in `knowledge_base.py` are **examples only**, clearly labelled as demo prices in the customer UI and assistant. Replace them with verified shop information before real sales. Address, hours, delivery areas/fees, and ingredients are intentionally left unconfigured.

The assistant order flow supports multiple pizza lines, crust selection, drinks, and a sample bundle deal. It collects these as structured cart data and includes them in the customer receipt and staff dashboard. All optional add-ons and their prices are demo placeholders, not verified restaurant offers.

Website assistant confirmation creates an order request for staff review; it does not contact a customer or place a real shop order. Staff can update request status in the dashboard. A phone order is sent to `ORDER_API_URL` only after the caller confirms and the shop API accepts it. Set `ORDER_API_TOKEN` if that endpoint uses Bearer authentication. Without an order API, a live phone order is not placed.

For phone calls, deploy to a public HTTPS host, configure `TWILIO_AUTH_TOKEN`, and set the provider's incoming voice webhook to `https://YOUR-HOST/voice/incoming` (POST). The current `<Gather>` / `<Say>` voice flow is turn-based; streaming audio, interruption/barge-in, and phone number provisioning require provider-specific setup and are not supplied by this local app.

## Important settings

- `GOOGLE_API_KEY` — new Gemini API key, kept in `.env`.
- `GEMINI_CHAT_MODEL`, `GEMINI_EMBEDDING_MODEL` — optional model overrides.
- `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID`, `ELEVENLABS_TTS_MODEL` — optional natural website voice; choose an Urdu-capable voice ID in your ElevenLabs account. The default model is `eleven_v3`.
- `DASHBOARD_USERNAME`, `DASHBOARD_PASSWORD` — required staff dashboard login.
- `APP_DB_PATH` — optional SQLite path; defaults to `pizza_assistant.sqlite3` beside `main.py`.
- `ORDER_API_URL`, `ORDER_API_TOKEN` — optional shop order system endpoint.
- `TWILIO_AUTH_TOKEN`, `VOICE_LANGUAGE` — phone webhook verification and speech language.

Do not expose the development server publicly as-is. Use HTTPS, keep secrets private, and set up a real shop menu, order endpoint, and telephony provider first.
