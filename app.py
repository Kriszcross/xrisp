import os
import uuid
import sqlite3
from datetime import datetime
from collections import Counter

import stripe
import pandas as pd
from PyPDF2 import PdfReader
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename

from openai import OpenAI
from sklearn.ensemble import RandomForestClassifier


# =========================
# CONFIG
# =========================
app = Flask(__name__)
app.secret_key = "change-this-secret"

client = OpenAI()  # uses OPENAI_API_KEY env var

stripe.api_key = os.environ.get("STRIPE_SECRET_KEY")
YOUR_DOMAIN = os.environ.get("YOUR_DOMAIN", "http://127.0.0.1:5000")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "xrisp.db")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB

ALLOWED_EXTENSIONS = {"pdf", "csv", "xlsx", "txt"}


# =========================
# SERVICES + PRICING (exact structure)
# =========================
SERVICES = [
    {
        "key": "automation",
        "name": "AI Business Process Automation",
        "who": "Small businesses · Agencies · Real estate offices · Medical offices · Law firms",
        "setup_range": "$1,500 – $3,500",
        "monthly_range": "$500 – $1,000",
        "outcomes": [
            "Email sorting & replies",
            "Invoice processing",
            "CRM updates",
            "Follow-ups",
            "Lead qualification",
            "Report generation",
        ],
        "monthly_price_env": "PRICE_AUTOMATION_MONTHLY",
        "default_setup_amount_cents": 250000,  # $2,500
    },
    {
        "key": "outreach",
        "name": "AI Lead Generation + Outreach Engine",
        "who": "Coaches · Realtors · Solar · Credit repair · Agencies · Local services",
        "setup_range": "$2,500 – $5,000",
        "monthly_range": "$1,000 – $2,000",
        "outcomes": [
            "Personalized outreach scripts",
            "Follow-up sequences",
            "Lead scoring",
            "Reply triage",
            "Booked call pipeline",
        ],
        # NOTE: We do NOT auto-send spam. We generate compliant drafts and workflows.
        "monthly_price_env": "PRICE_OUTREACH_MONTHLY",
        "default_setup_amount_cents": 350000,  # $3,500
    },
    {
        "key": "chatbot",
        "name": "AI Sales Chatbot for Websites",
        "who": "E-commerce · Service businesses · Agencies · SaaS startups",
        "setup_range": "$750 – $2,000",
        "monthly_range": "$250 – $500",
        "outcomes": [
            "Trained on your business FAQs",
            "Qualifies leads",
            "Books appointments",
            "Handles objections",
        ],
        "monthly_price_env": "PRICE_CHATBOT_MONTHLY",
        "default_setup_amount_cents": 125000,  # $1,250
    },
    {
        "key": "real_estate",
        "name": "AI Real Estate Deal Analyzer",
        "who": "Real estate investors · Wholesalers · Airbnb hosts",
        "setup_range": "$149 per deal (or setup custom)",
        "monthly_range": "$99 – $199",
        "outcomes": [
            "Cash flow",
            "Cap rate",
            "Risk flags",
            "Buy/Hold/Pass",
            "Negotiation angles",
        ],
        "monthly_price_env": "PRICE_RE_DEAL_MONTHLY",
        "default_setup_amount_cents": 14900,  # $149 per deal (one-time)
    },
    {
        "key": "finance",
        "name": "AI Financial Report + Forecasting",
        "who": "Founders · Startups · CFOs · Business owners",
        "setup_range": "$1,000 – $5,000 per report",
        "monthly_range": "$500 – $2,000",
        "outcomes": [
            "Executive summaries",
            "Forecasts",
            "Risk analysis",
            "Recommendations",
        ],
        "monthly_price_env": "PRICE_FINANCE_MONTHLY",
        "default_setup_amount_cents": 200000,  # $2,000
    },
    {
        "key": "job",
        "name": "AI Resume + Interview + Job Offer Engine",
        "who": "Job seekers · College students · Career switchers",
        "setup_range": "$299 one-time",
        "monthly_range": "$39/month ongoing",
        "outcomes": [
            "Resume rewrite",
            "Job-specific customization",
            "Interview Q&A",
            "Salary negotiation scripts",
        ],
        "monthly_price_env": "PRICE_JOB_MONTHLY",
        "default_setup_amount_cents": 29900,  # $299
    },
    {
        "key": "marketing",
        "name": "AI Marketing Intelligence Reports",
        "who": "Brands · Agencies · E-commerce",
        "setup_range": "$2,500 – $10,000",
        "monthly_range": "$1,000+/month",
        "outcomes": [
            "What’s working",
            "What’s failing",
            "What to do next",
        ],
        "monthly_price_env": "PRICE_MARKETING_MONTHLY",
        "default_setup_amount_cents": 350000,  # $3,500
    },
    {
        "key": "compliance",
        "name": "AI Compliance & Risk Scanner",
        "who": "Businesses · HR teams · Law-adjacent firms",
        "setup_range": "$750 – $3,000 per audit",
        "monthly_range": "$300 – $1,000/month",
        "outcomes": [
            "Contract/policy red flags",
            "Missing clauses",
            "Risk flags + action steps",
        ],
        "monthly_price_env": "PRICE_COMPLIANCE_MONTHLY",
        "default_setup_amount_cents": 150000,  # $1,500
    },
]

SERVICES_BY_KEY = {s["key"]: s for s in SERVICES}


# =========================
# DB
# =========================
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = db()
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS intakes (
        id TEXT PRIMARY KEY,
        created_at TEXT,
        service_key TEXT,
        name TEXT,
        email TEXT,
        company TEXT,
        industry TEXT,
        budget TEXT,
        goals TEXT,
        notes TEXT,
        status TEXT DEFAULT 'new'
    )
    """)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS uploads (
        id TEXT PRIMARY KEY,
        created_at TEXT,
        service_key TEXT,
        filename TEXT,
        stored_path TEXT
    )
    """)
    conn.commit()
    conn.close()

init_db()


# =========================
# FILE + ANALYSIS
# =========================
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def save_upload(file_storage):
    filename = secure_filename(file_storage.filename)
    ext = filename.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file_storage.save(path)
    return path, ext, filename

def extract_text_pdf(path: str) -> str:
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        try:
            text += page.extract_text() or ""
        except Exception:
            continue
    return text

def basic_keywords(text: str, top_n=10):
    words = text.split()
    lowered = [w.strip(".,!?;:()[]").lower() for w in words if len(w) > 3]
    counts = Counter(lowered).most_common(top_n)
    return len(words), counts

def ai_doc_brain(text: str, mode: str):
    prompt = f"""
You are XRISP, a high-ticket AI analyst.
Mode: {mode}

Return ONLY valid JSON in this format:

{{
  "summary": "...",
  "key_insights": ["...", "..."],
  "risks": ["...", "..."],
  "recommended_actions": ["...", "..."],
  "deliverables": ["...", "..."]
}}

DOCUMENT:
{text}
"""
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )
        import json
        return json.loads(resp.choices[0].message.content)
    except Exception as e:
        return {
            "summary": "",
            "key_insights": [],
            "risks": [f"AI error: {e}"],
            "recommended_actions": [],
            "deliverables": []
        }

def ml_lead_score_demo(df: pd.DataFrame):
    """
    ML demo: If the CSV has numeric columns, we train a quick classifier to predict
    a 'won' column if it exists; otherwise returns None.
    This is a placeholder to show 'ML included' without lying.
    """
    if "won" not in [c.lower() for c in df.columns]:
        return None
    won_col = [c for c in df.columns if c.lower() == "won"][0]
    y = df[won_col]
    X = df.select_dtypes(include="number").drop(columns=[won_col], errors="ignore")
    if X.shape[1] < 2:
        return None
    try:
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X.fillna(0), y)
        importances = sorted(zip(X.columns, model.feature_importances_), key=lambda x: x[1], reverse=True)[:5]
        return [{"feature": f, "importance": round(float(i), 4)} for f, i in importances]
    except Exception:
        return None


# =========================
# CHATBOT (sales + intake)
# =========================
def ai_sales_chat(message: str):
    guard = """
Rules:
- Ask 1-2 short questions to qualify the user.
- Recommend 1 best service and 1 optional add-on.
- Always include a price range (setup + monthly) from the XRISP pricing model.
- Offer a next step: "Submit intake" or "Book call".
- Do not promise guaranteed results.
"""
    pricing = "\n".join([
        f"- {s['name']} ({s['setup_range']} setup, {s['monthly_range']} monthly) key={s['key']}"
        for s in SERVICES
    ])
    prompt = f"""{guard}

Pricing model:
{pricing}

User message:
{message}

Return ONLY JSON:
{{
  "recommended_service_key": "automation|outreach|chatbot|real_estate|finance|job|marketing|compliance",
  "why": "...",
  "questions": ["...", "..."],
  "next_step": "intake|call",
  "reply": "..."
}}
"""
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4
        )
        import json
        return json.loads(resp.choices[0].message.content)
    except Exception as e:
        return {
            "recommended_service_key": "automation",
            "why": "Fallback due to AI error.",
            "questions": ["What industry are you in?", "What task do you want automated first?"],
            "next_step": "intake",
            "reply": f"AI error: {e}"
        }


# =========================
# ROUTES
# =========================
@app.route("/")
def home():
    return render_template("home.html", title="XRISP · High-Ticket AI Services", services=SERVICES)

@app.route("/services")
def services():
    return render_template("services.html", title="Services & Pricing", services=SERVICES)

@app.route("/intake/<service_key>", methods=["GET", "POST"])
def intake(service_key):
    svc = SERVICES_BY_KEY.get(service_key)
    if not svc:
        flash("Unknown service.")
        return redirect(url_for("services"))

    if request.method == "POST":
        data = {
            "id": uuid.uuid4().hex,
            "created_at": datetime.utcnow().isoformat(),
            "service_key": service_key,
            "name": request.form.get("name", "").strip(),
            "email": request.form.get("email", "").strip(),
            "company": request.form.get("company", "").strip(),
            "industry": request.form.get("industry", "").strip(),
            "budget": request.form.get("budget", "").strip(),
            "goals": request.form.get("goals", "").strip(),
            "notes": request.form.get("notes", "").strip(),
        }
        conn = db()
        conn.execute("""
            INSERT INTO intakes (id, created_at, service_key, name, email, company, industry, budget, goals, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data["id"], data["created_at"], data["service_key"], data["name"], data["email"],
            data["company"], data["industry"], data["budget"], data["goals"], data["notes"]
        ))
        conn.commit()
        conn.close()
        flash("Intake submitted. Next: pick setup or monthly.")
        return redirect(url_for("checkout_options", service_key=service_key, intake_id=data["id"]))

    return render_template("intake.html", title=f"Intake · {svc['name']}", service=svc)

@app.route("/analyze", methods=["GET", "POST"])
def analyze():
    """
    Upload a file and get AI analysis + optional ML demo on CSV.
    Used as deliverable engine behind multiple services.
    """
    service_key = request.args.get("service", "automation")
    svc = SERVICES_BY_KEY.get(service_key, SERVICES_BY_KEY["automation"])
    result = None

    if request.method == "POST":
        if "file" not in request.files:
            flash("No file uploaded.")
            return redirect(request.url)
        file = request.files["file"]
        if file.filename == "":
            flash("No file selected.")
            return redirect(request.url)
        if not allowed_file(file.filename):
            flash("Unsupported file type. Use PDF/CSV/XLSX/TXT.")
            return redirect(request.url)

        path, ext, original = save_upload(file)

        # record upload
        conn = db()
        conn.execute(
            "INSERT INTO uploads (id, created_at, service_key, filename, stored_path) VALUES (?, ?, ?, ?, ?)",
            (uuid.uuid4().hex, datetime.utcnow().isoformat(), service_key, original, path)
        )
        conn.commit()
        conn.close()

        text = ""
        table_preview_html = None
        ml = None

        if ext == "pdf":
            text = extract_text_pdf(path)
        elif ext == "txt":
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        elif ext in ("csv", "xlsx"):
            df = pd.read_csv(path) if ext == "csv" else pd.read_excel(path)
            table_preview_html = df.head().to_html(classes="data-table", index=False)
            # keep AI input limited
            text = df.to_csv(index=False)[:8000]
            ml = ml_lead_score_demo(df)

        wc, keywords = basic_keywords(text) if text else (0, [])
        ai = ai_doc_brain(text, mode=service_key) if text else None

        result = {
            "service": svc,
            "filename": original,
            "ext": ext,
            "word_count": wc,
            "keywords": keywords,
            "table_preview_html": table_preview_html,
            "ml": ml,
            "ai": ai
        }

    return render_template("analyze.html", title="Deliverable Engine", service=svc, result=result)

@app.route("/chat", methods=["POST"])
def chat():
    payload = request.get_json(force=True)
    msg = (payload.get("message") or "").strip()
    if not msg:
        return jsonify({"error": "Empty message"}), 400
    data = ai_sales_chat(msg)
    return jsonify(data)

@app.route("/checkout/<service_key>")
def checkout_options(service_key):
    svc = SERVICES_BY_KEY.get(service_key)
    if not svc:
        flash("Unknown service.")
        return redirect(url_for("services"))
    intake_id = request.args.get("intake_id", "")
    return render_template("checkout.html", title="Checkout", service=svc, intake_id=intake_id)

@app.route("/create-checkout-session/setup/<service_key>", methods=["POST"])
def create_setup_checkout(service_key):
    svc = SERVICES_BY_KEY.get(service_key)
    if not svc:
        return "Unknown service", 400

    amount_cents = int(request.form.get("amount_cents", svc["default_setup_amount_cents"]))
    intake_id = request.form.get("intake_id", "")

    session = stripe.checkout.Session.create(
        mode="payment",
        payment_method_types=["card"],
        line_items=[{
            "price_data": {
                "currency": "usd",
                "unit_amount": amount_cents,
                "product_data": {"name": f"{svc['name']} · Setup"},
            },
            "quantity": 1,
        }],
        metadata={
            "service_key": svc["key"],
            "intake_id": intake_id,
            "type": "setup"
        },
        success_url=YOUR_DOMAIN + "/success",
        cancel_url=YOUR_DOMAIN + "/cancel",
    )
    return redirect(session.url, code=303)

@app.route("/create-checkout-session/monthly/<service_key>", methods=["POST"])
def create_monthly_checkout(service_key):
    svc = SERVICES_BY_KEY.get(service_key)
    if not svc:
        return "Unknown service", 400

    price_id = os.environ.get(svc["monthly_price_env"])
    if not price_id:
        return f"Missing env var {svc['monthly_price_env']} (Stripe Price ID).", 400

    intake_id = request.form.get("intake_id", "")

    session = stripe.checkout.Session.create(
        mode="subscription",
        payment_method_types=["card"],
        line_items=[{"price": price_id, "quantity": 1}],
        metadata={
            "service_key": svc["key"],
            "intake_id": intake_id,
            "type": "subscription"
        },
        success_url=YOUR_DOMAIN + "/success",
        cancel_url=YOUR_DOMAIN + "/cancel",
    )
    return redirect(session.url, code=303)

@app.route("/admin/intakes")
def admin_intakes():
    conn = db()
    rows = conn.execute("SELECT * FROM intakes ORDER BY created_at DESC LIMIT 200").fetchall()
    conn.close()
    return render_template("admin_intakes.html", title="Admin · Intakes", rows=rows)

@app.route("/success")
def success():
    return render_template("success.html", title="Payment Successful")

@app.route("/cancel")
def cancel():
    return render_template("cancel.html", title="Payment Canceled")


if __name__ == "__main__":
    app.run(debug=True)
