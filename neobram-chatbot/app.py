from flask import Flask, request, jsonify
from flask_cors import CORS
from rag_engine import query_chatbot

app = Flask(__name__)
CORS(app)

@app.route("/chat", methods=["POST"])
def chat():
    data     = request.json
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    result = query_chatbot(question)

    return jsonify({
        "question":       question,
        "answer":         result["answer"],
        "sources":        result["sources"],
        "classification": result["classification"]
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "✅ Neobram Chatbot is running!"})

if __name__ == "__main__":
    app.run(debug=True, port=5000)