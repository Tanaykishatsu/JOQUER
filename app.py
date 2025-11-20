# app.py - GROQ API Integration
import os
import logging
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from dotenv import load_dotenv

# Try to import groq
try:
    from groq import Groq
except Exception as imp_err:
    Groq = None
    import_error = imp_err

# Load .env
load_dotenv()

# --- Config ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# Popular GROQ models: llama-3.3-70b-versatile, llama-3.1-8b-instant, mixtral-8x7b-32768, gemma2-9b-it
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 5000))
DEBUG = os.getenv("FLASK_DEBUG", "true").lower() in ("1", "true", "yes")

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

client = None
init_error = None

def init_groq_client():
    """
    Initialize the GROQ client with API key
    """
    global client, init_error

    if Groq is None:
        init_error = (
            "groq SDK not installed. "
            "Run: pip install groq\nImport error: " + str(import_error)
        )
        logger.error(init_error)
        return

    if not GROQ_API_KEY:
        init_error = "GROQ_API_KEY not found in environment variables. Please add it to your .env file."
        logger.error(init_error)
        return

    try:
        logger.info("Initializing GROQ client with API key...")
        client = Groq(api_key=GROQ_API_KEY)
        logger.info("✓ Successfully initialized GROQ client")
        logger.info(f"✓ Using model: {GROQ_MODEL}")
    except Exception as e:
        init_error = f"Failed to initialize GROQ client: {e}"
        logger.exception(init_error)
        client = None

# Initialize at startup
init_groq_client()

# --- Flask app ---
app = Flask(__name__, template_folder="templates")
CORS(app)

@app.route("/", methods=["GET"])
def home():
    tpl = os.path.join(app.template_folder or "templates", "index.html")
    if os.path.exists(tpl):
        return render_template("index.html")
    return (
        "<h2>GROQ Chatbot Server</h2>"
        f"<p>✓ Client initialized: {client is not None}</p>"
        f"<p>Model: {GROQ_MODEL}</p>"
        f"<pre>Error: {init_error or 'None'}</pre>"
        "<p>Use POST /chat with JSON {\"message\":\"...\"}</p>"
        "<hr>"
        "<p><strong>Available GROQ Models:</strong></p>"
        "<ul>"
        "<li>llama-3.3-70b-versatile (recommended - fast and capable)</li>"
        "<li>llama-3.1-8b-instant (fastest)</li>"
        "<li>mixtral-8x7b-32768 (good for long context)</li>"
        "<li>gemma2-9b-it (efficient)</li>"
        "</ul>"
    )

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok", 
        "client_initialized": client is not None,
        "model": GROQ_MODEL,
        "provider": "GROQ"
    }), 200

@app.route("/chat", methods=["POST"])
def chat():
    if client is None:
        logger.error("GROQ client not initialized. init_error: %s", init_error)
        return jsonify({
            "error": "GROQ client not initialized. Check server logs.", 
            "init_error": str(init_error),
            "help": "Make sure GROQ_API_KEY is set in your .env file"
        }), 500

    try:
        payload = request.get_json(force=True)
    except Exception as e:
        logger.exception("Invalid JSON body")
        return jsonify({"error": "Invalid JSON body", "raw": str(e)}), 400

    message = (payload.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Message cannot be empty"}), 400

    try:
        logger.info("Calling GROQ model=%s for message length=%d", GROQ_MODEL, len(message))

        # Call GROQ API
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": message,
                }
            ],
            model=GROQ_MODEL,
        )

        # Extract reply from response
        reply = chat_completion.choices[0].message.content

        logger.info("✓ Reply generated successfully (length: %d chars)", len(reply) if reply else 0)
        
        # Include usage stats if available
        usage_info = {}
        if hasattr(chat_completion, 'usage'):
            usage = chat_completion.usage
            usage_info = {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            }
            logger.info(f"Token usage: {usage_info}")

        return jsonify({
            "reply": reply,
            "model": GROQ_MODEL,
            "usage": usage_info
        }), 200

    except Exception as e:
        logger.exception("Error calling GROQ: %s", e)
        error_str = str(e).lower()
        
        if "api key" in error_str or "unauthorized" in error_str or "401" in error_str:
            return jsonify({
                "error": "Invalid GROQ API key. Please check your .env file",
                "raw": str(e)
            }), 401
        if "rate limit" in error_str or "429" in error_str:
            return jsonify({
                "error": "GROQ rate limit exceeded. Please try again later.",
                "raw": str(e)
            }), 429
        if "model" in error_str and "not found" in error_str:
            return jsonify({
                "error": f"Model '{GROQ_MODEL}' not found. Try: llama-3.3-70b-versatile, llama-3.1-8b-instant, mixtral-8x7b-32768",
                "raw": str(e)
            }), 404
        
        return jsonify({
            "error": "Server error calling GROQ", 
            "raw": str(e)
        }), 500

if __name__ == "__main__":
    logger.info("="*60)
    logger.info("🚀 Starting GROQ Chatbot Server")
    logger.info("="*60)
    logger.info("Host: %s:%s", HOST, PORT)
    logger.info("Debug mode: %s", DEBUG)
    logger.info("Model: %s", GROQ_MODEL)
    logger.info("Client initialized: %s", client is not None)
    if client is None:
        logger.error("⚠️  GROQ client failed to initialize!")
        logger.error("Make sure you have:")
        logger.error("  1. Installed groq: pip install groq")
        logger.error("  2. Set GROQ_API_KEY in your .env file")
    logger.info("="*60)
    app.run(host=HOST, port=PORT, debug=DEBUG)