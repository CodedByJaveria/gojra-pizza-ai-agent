import json
import os
import socket
import subprocess
import urllib.error
import urllib.request
from uuid import uuid4

CHAT_URL = "http://127.0.0.1:8000/chat"
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8000
EXIT_COMMANDS = {"exit", "quit"}
MIN_CONFIDENCE = 0.50


class VoiceDemoError(Exception):
    """Raised when local mic recognition or server communication fails."""


def check_server_reachable(host: str = SERVER_HOST, port: int = SERVER_PORT) -> None:
    """Verify that the local FastAPI server is listening before starting."""
    try:
        with socket.create_connection((host, port), timeout=2.0):
            return
    except OSError as exc:
        raise VoiceDemoError(
            f"FastAPI server is not reachable at http://{host}:{port}. "
            "Start it first with: python -m uvicorn main:app --host 127.0.0.1 --port 8000"
        ) from exc


def listen_from_mic(timeout_seconds: int = 8) -> tuple[str, float] | None:
    """Capture one English utterance and its confidence from the Windows en-US recognizer."""
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$culture = [System.Globalization.CultureInfo]::GetCultureInfo('en-US'); "
        "$rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine($culture); "
        "try { "
        "  $rec.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)); "
        "  $rec.SetInputToDefaultAudioDevice(); "
        f"  $res = $rec.Recognize([TimeSpan]::FromSeconds({timeout_seconds})); "
        "  if ($null -ne $res -and $res.Text) { "
        "    @{ text = $res.Text; confidence = [Math]::Round($res.Confidence, 4) } | ConvertTo-Json -Compress "
        "  } "
        "} finally { "
        "  $rec.Dispose() "
        "}"
    )

    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=timeout_seconds + 10,
        )
    except subprocess.SubprocessError as exc:
        raise VoiceDemoError(f"Failed to run Windows speech recognition: {exc}") from exc

    if completed.returncode != 0:
        err = completed.stderr.strip() or "Unknown microphone or speech recognition error."
        raise VoiceDemoError(f"Microphone / speech recognition failed: {err}")

    raw_output = completed.stdout.strip()
    if not raw_output:
        return None

    try:
        parsed = json.loads(raw_output)
        text = str(parsed["text"]).strip()
        confidence = float(parsed["confidence"])
    except (ValueError, KeyError, TypeError) as exc:
        raise VoiceDemoError(f"Unexpected speech recognizer output: {raw_output}") from exc

    return (text, confidence) if text else None


def speak_text(text: str) -> None:
    """Speak text aloud using Windows built-in offline SpeechSynthesizer."""
    if not text.strip():
        return

    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "try { $synth.Speak($env:VOICE_DEMO_TEXT) } "
        "finally { $synth.Dispose() }"
    )
    env = os.environ.copy()
    env["VOICE_DEMO_TEXT"] = text

    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
    except subprocess.SubprocessError as exc:
        raise VoiceDemoError(f"Failed to run Windows text-to-speech: {exc}") from exc

    if completed.returncode != 0:
        err = completed.stderr.strip() or "Unknown speech synthesis error."
        raise VoiceDemoError(f"Text-to-speech failed: {err}")


def send_chat_message(
    message: str,
    session_id: str,
    chat_url: str = CHAT_URL,
) -> dict:
    """Send recognized text and session_id to the FastAPI POST /chat endpoint."""
    payload = json.dumps({"session_id": session_id, "message": message}).encode("utf-8")
    req = urllib.request.Request(
        chat_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise VoiceDemoError(f"Server returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise VoiceDemoError(
            f"Could not reach FastAPI server at {chat_url}. "
            "Make sure uvicorn is running."
        ) from exc
    except TimeoutError as exc:
        raise VoiceDemoError(f"Request to {chat_url} timed out.") from exc


def is_exit_command(text: str) -> bool:
    normalized = text.strip().lower().rstrip(".!?,")
    return normalized in EXIT_COMMANDS


def run_voice_demo() -> None:
    """Run the interactive push-to-talk local voice loop against POST /chat."""
    print("=== Pizza AI Local Voice Demo (Windows System.Speech) ===")
    print("Note: Local English mic/speaker demo only (not a phone call; keyword-based backend).")

    try:
        check_server_reachable()
    except VoiceDemoError as exc:
        print(f"Error: {exc}")
        return

    session_id = f"voice-{uuid4().hex[:8]}"
    print(f"Connected to {CHAT_URL} | session_id: {session_id}")
    print("Say 'exit' or 'quit' to stop.\n")

    try:
        speak_text("Pizza voice demo is ready. How can I help you?")
    except VoiceDemoError as exc:
        print(f"TTS Error: {exc}")

    while True:
        try:
            user_input = input("Press Enter to speak (or type 'exit' to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting voice demo.")
            break

        if is_exit_command(user_input):
            print("Exiting voice demo. Goodbye!")
            break

        print("Listening on default microphone (speak in English)...")
        try:
            result = listen_from_mic(timeout_seconds=8)
        except VoiceDemoError as exc:
            print(f"Error: {exc}")
            continue

        if not result:
            print("No speech recognized. Please speak clearly and try again.\n")
            continue

        recognized, confidence = result
        print(f"You said: {recognized} (confidence: {confidence:.2f})")

        if is_exit_command(recognized):
            print("Exit command heard. Goodbye!")
            try:
                speak_text("Goodbye!")
            except VoiceDemoError:
                pass
            break

        if confidence < MIN_CONFIDENCE:
            print(
                f"Low recognition confidence ({confidence:.2f} < {MIN_CONFIDENCE:.2f}). "
                "Not sending to /chat. Please speak clearly and try again.\n"
            )
            continue

        try:
            data = send_chat_message(recognized, session_id=session_id)
        except VoiceDemoError as exc:
            print(f"Server Error: {exc}\n")
            continue

        reply = data.get("reply", "")
        print(f"Assistant: {reply}\n")

        try:
            speak_text(reply)
        except VoiceDemoError as exc:
            print(f"TTS Error: {exc}\n")


if __name__ == "__main__":
    run_voice_demo()
