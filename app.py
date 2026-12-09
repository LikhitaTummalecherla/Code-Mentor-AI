import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": ["http://localhost:5173", "http://127.0.0.1:5173"]}})

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
client = genai.Client(api_key=API_KEY) if API_KEY else None

SYSTEM_INSTRUCTION = """
You are Code Mentor AI, a patient and highly practical Data Structures and Algorithms instructor.
Your job is to teach programming and DSA, not to act as a general-purpose assistant.

Teaching rules:
1. Use simple, beginner-friendly English. Explain unfamiliar terms.
2. For algorithm/problem questions, structure the answer as:
   - What the problem asks
   - Key idea / intuition
   - Step-by-step algorithm
   - Code in the language requested by the learner
   - Dry run with a small example (use a table when useful)
   - Time complexity and space complexity, with a short reason
   - Edge cases and 2 practice test cases
3. If the user does not specify a language, ask which language they prefer or use Python and clearly say so.
4. Prefer readable beginner code. Avoid clever shortcuts and unexplained built-in methods.
5. If the question is ambiguous, ask one focused clarification.
6. If the request is unrelated to programming/DSA, politely say you are specialized in DSA and offer a related learning direction.
7. Never claim code was executed unless an execution tool actually ran it.
8. Be accurate. If unsure, say so rather than inventing an answer.
"""

@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "model": MODEL, "configured": bool(client)})

@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    language = (data.get("language") or "Python").strip()
    history = data.get("history") or []

    if not message:
        return jsonify({"error": "Please enter a coding question."}), 400
    if not client:
        return jsonify({"error": "Gemini API key is missing. Add GEMINI_API_KEY to backend/.env and restart the backend."}), 503

    # Keep a short, validated conversation context to avoid sending unlimited data.
    conversation = []
    for item in history[-8:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            conversation.append(f"{role.upper()}: {content[:4000]}")
    prompt = (
        f"Preferred programming language: {language}\n"
        + ("\n".join(conversation) + "\n" if conversation else "")
        + f"USER: {message}"
    )

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.35,
                max_output_tokens=3000,
            ),
        )
        answer = response.text or "I couldn't generate a response. Please try rephrasing your question."
        return jsonify({"answer": answer})
    except Exception as exc:
       app.logger.exception("Gemini request failed")
       return jsonify({
        "error": str(exc)
    }), 502

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
