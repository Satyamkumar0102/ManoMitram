from flask import Flask, render_template, request, jsonify, redirect, url_for, session
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import timedelta

# Import DB helpers and models
from models_rag_enabled import (
    get_user_by_email,
    get_or_create_user_by_email,
    create_conversation,
    save_message,
    get_recent_messages,
    get_user_conversations,
)

# LLM (RAG-enabled)
import llm_client as llm

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = "manomitram-secret-key"
app.permanent_session_lifetime = timedelta(days=7)



@app.route("/")
def home():
    if "username" not in session:
        return redirect(url_for("login"))
    return redirect(url_for("chat_ui"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "").strip()

    user = get_user_by_email(email)
    if not user:
        return render_template("login.html", error="User does not exist")

    if not check_password_hash(user.password_hash, password):
        return render_template("login.html", error="Incorrect password")

    # Login success
    session["username"] = email
    session["user_id"] = str(user.id)

    return redirect(url_for("chat_ui"))


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html")

    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "").strip()

    if not name or not email or not password:
        return render_template("signup.html", error="All fields are required")

    password_hash = generate_password_hash(password)
    user = get_or_create_user_by_email(name, email, password_hash)

    session["username"] = email
    session["user_id"] = str(user.id)

    return redirect(url_for("chat_ui"))


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


#                   CHAT UI PAGE (index.html)


@app.route("/chat_ui")
def chat_ui():
    if "username" not in session:
        return redirect(url_for("login"))

    return render_template(
        "index.html",
        username=session["username"],
        conversation_id=""
    )

#               SIDEBAR: LIST ALL CONVERSATIONS

@app.route("/conversations", methods=["GET", "POST"])
def conversations():
    if "user_id" not in session:
        return jsonify({"error": "not logged in"}), 401

    user_id = session["user_id"]

    if request.method == "POST":
        conv = create_conversation(user_id)
        return jsonify({"id": str(conv.id), "title": conv.title})

    result = get_user_conversations(user_id)
    return jsonify({"conversations": result})


#               LOAD CHAT HISTORY

@app.route("/history")
def history():
    conv_id = request.args.get("conversation_id")
    if not conv_id:
        return jsonify({"history": [], "conversation_id": ""})

    msgs = get_recent_messages(conv_id, limit=50)
    history = [{"role": m.role, "content": m.content} for m in msgs]

    return jsonify({"history": history, "conversation_id": conv_id})


#               DELETE A CONVERSATION

@app.route("/chat/<conv_id>/delete", methods=["POST"])
def delete_chat(conv_id):
    from models_rag_enabled import SessionLocal, Conversation

    with SessionLocal() as s:
        row = s.query(Conversation).filter(Conversation.id == conv_id).one_or_none()
        if row:
            s.delete(row)
            s.commit()

    return jsonify({"deleted": True})

#               SEND MESSAGE (LLM + RAG)

@app.route("/chat", methods=["POST"])
def chat():
    if "user_id" not in session:
        return jsonify({"error": "not logged in"}), 401

    user_id = session["user_id"]
    user_text = request.json.get("message", "").strip()
    conv_id = request.json.get("conversation_id", "")

    # Create conversation if first message
    if not conv_id:
        conv = create_conversation(user_id)
        conv_id = str(conv.id)

    # Save user message
    save_message(conv_id, "user", user_text)

    # Get history
    history = get_recent_messages(conv_id, limit=8)
    history_list = [{"role": h.role, "content": h.content} for h in history]

    # LLM answer
    reply = llm.generate_reply(user_text, history_list)

    # Save assistant message
    save_message(conv_id, "assistant", reply)

    return jsonify({
        "conversation_id": conv_id,
        "reply": reply
    })

#                   START SERVER

if __name__ == "__main__":
    print("Starting ManoMitram on http://127.0.0.1:5000 ...")
    app.run(debug=True)
