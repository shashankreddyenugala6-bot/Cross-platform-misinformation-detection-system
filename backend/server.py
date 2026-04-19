from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib
import os
import re
import json
import sqlite3
import requests
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ── Paths ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

# ── Load ML model ────────────────────────────────────────────────────────
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))

# ── SQLite (reliable fallback) ───────────────────────────────────────────
DB_PATH = os.path.join(BASE_DIR, "misinfo.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS posts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT,
            scraped INTEGER DEFAULT 0,
            url TEXT DEFAULT '',
            platform TEXT,
            status TEXT,
            confidence REAL,
            explanation TEXT,
            analysis_text TEXT DEFAULT '',
            factors TEXT DEFAULT '{}',
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

def save_record(record: dict):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """INSERT INTO posts (text, scraped, url, platform, status, confidence,
           explanation, analysis_text, factors, timestamp)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            record.get("text", ""),
            1 if record.get("scraped") else 0,
            record.get("url", ""),
            record.get("platform", ""),
            record.get("status", ""),
            record.get("confidence", 0),
            json.dumps(record.get("explanation", {})),
            record.get("analysis_text", ""),
            json.dumps(record.get("factors", {})),
            record.get("timestamp", datetime.now().isoformat()),
        ),
    )
    conn.commit()
    conn.close()

def get_all_records():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM posts ORDER BY timestamp DESC").fetchall()
    conn.close()
    results = []
    for r in rows:
        d = dict(r)
        try:
            d["explanation"] = json.loads(d.get("explanation", "{}"))
        except Exception:
            d["explanation"] = {}
        try:
            d["factors"] = json.loads(d.get("factors", "{}"))
        except Exception:
            d["factors"] = {}
        d["scraped"] = bool(d.get("scraped"))
        results.append(d)
    return results

# ── OpenAI client ────────────────────────────────────────────────────────
openai_client = None
api_key = os.getenv("OPENAI_API_KEY", "")
if api_key:
    try:
        openai_client = OpenAI(api_key=api_key)
        print("✅ OpenAI client ready")
    except Exception:
        print("⚠️  OpenAI client failed to initialise")

# ── FastAPI ──────────────────────────────────────────────────────────────
app = FastAPI(title="Cross-Platform Misinformation Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Models ───────────────────────────────────────────────────────────────
class PostRequest(BaseModel):
    text: str
    platform: str


# ── URL scraping ─────────────────────────────────────────────────────────
# Platforms that block scraping — analyse the URL string itself instead
UNSCRAPABLE = (
    "youtube.com", "youtu.be",
    "twitter.com", "x.com",
    "instagram.com",
    "facebook.com", "fb.com",
    "tiktok.com",
)


def is_unscrapable(url: str) -> bool:
    return any(d in url.lower() for d in UNSCRAPABLE)


def scrape_url(url: str) -> str:
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        resp = requests.get(url, headers=headers, timeout=8)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        
        if is_unscrapable(url):
            title = soup.title.string if soup.title else ""
            return title.strip() if title else ""
            
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator=" ", strip=True)
        return text[:3000] if text else ""
    except Exception:
        return ""


def extract_url(text: str):
    pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
    match = re.search(pattern, text)
    return match.group(0) if match else None


# ── Factor Analysis ─────────────────────────────────────────────────────
def compute_factors(text: str, prediction_prob: float, status: str) -> dict:
    """Compute 5-dimension analysis factors for the radar chart."""
    text_lower = text.lower()

    # 1. Sensational Language (higher = more sensational)
    sensational = ["exposed", "shocking", "breaking", "leaked", "urgent", "banned",
                   "censored", "wake up", "share before", "they don't want",
                   "miracle", "cure", "guaranteed", "secret", "conspiracy"]
    lang_hits = sum(1 for w in sensational if w in text_lower)
    language = min(100, lang_hits * 18 + 10)

    # 2. Source Credibility (higher = more credible)
    credible = ["according to", "study", "research", "report", "official",
                "published", "peer-reviewed", "data", "confirmed", "university",
                "journal", "institute", "organization", "agency"]
    cred_hits = sum(1 for w in credible if w in text_lower)
    source_credibility = min(100, cred_hits * 16 + 8)

    # 3. Emotional Tone (higher = more emotional/manipulative)
    caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    excl_count = text.count("!")
    emotional_words = ["shocking", "outrage", "disgusting", "terrifying", "horrifying",
                       "unbelievable", "insane", "evil", "hate", "destroy"]
    emo_hits = sum(1 for w in emotional_words if w in text_lower)
    emotional_tone = min(100, int(caps_ratio * 150) + excl_count * 12 + emo_hits * 15 + 5)

    # 4. Pattern Match (ML model confidence)
    pattern_match = int(prediction_prob * 100)

    # 5. Factual Evidence / Content Verification (higher = more evidence)
    factual = ["data", "statistics", "percent", "study", "evidence", "source",
               "cited", "reference", "verified", "fact-check", "confirmed by"]
    fact_hits = sum(1 for w in factual if w in text_lower)
    has_url = bool(extract_url(text))
    content_verification = min(100, fact_hits * 14 + (25 if has_url else 0) + 8)

    return {
        "language": language,
        "source_credibility": source_credibility,
        "emotional_tone": emotional_tone,
        "pattern_match": pattern_match,
        "content_verification": content_verification,
    }


# ── OpenAI explanation ───────────────────────────────────────────────────
def get_ai_explanation(text: str, status: str, confidence: float, platform: str) -> dict:
    if not openai_client:
        return fallback_explanation(text, status, confidence)

    try:
        prompt = f"""You are an expert misinformation analyst. A piece of content from {platform} has been classified as "{status}" with {confidence}% confidence.

Analyze the following content and provide:
1. A detailed explanation (2-3 sentences) of why this content is classified as {status}
2. A list of 3-5 key indicators/signals that contributed to this classification
3. A risk assessment (Low / Medium / High / Critical)
4. Recommendations for the reader (1-2 sentences)

Content: \"{text[:1500]}\"

Respond in this exact JSON format:
{{
  "summary": "detailed explanation here",
  "indicators": ["indicator 1", "indicator 2", "indicator 3"],
  "risk_level": "Low|Medium|High|Critical",
  "recommendation": "what the reader should do"
}}"""

        response = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=500,
        )

        content = response.choices[0].message.content.strip()
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        result = json.loads(content)
        return result

    except Exception as e:
        print(f"OpenAI error: {e}")
        return fallback_explanation(text, status, confidence)


def fallback_explanation(text: str, status: str, confidence: float) -> dict:
    indicators = []
    text_lower = text.lower()

    sensational_words = ["exposed", "shocking", "breaking", "leaked", "they don't want",
                         "share before", "wake up", "urgent", "banned", "censored"]
    caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    exclamation_count = text.count("!")

    if any(w in text_lower for w in sensational_words):
        indicators.append("Contains sensational or alarmist language designed to provoke emotional reaction")
    if caps_ratio > 0.3:
        indicators.append("Excessive use of capital letters — a common manipulation tactic to simulate urgency")
    if exclamation_count > 2:
        indicators.append("Multiple exclamation marks indicate emotional appeal rather than factual reporting")
    if "source" not in text_lower and "study" not in text_lower and "report" not in text_lower:
        indicators.append("No credible sources, studies, or references cited to support claims")
    if any(w in text_lower for w in ["cure", "miracle", "guaranteed"]):
        indicators.append("Makes extraordinary unverified claims (miracle cures, guarantees)")
    if any(w in text_lower for w in ["government", "conspiracy", "cover-up", "secret"]):
        indicators.append("Contains conspiracy-related terminology suggesting hidden agendas")
    if any(w in text_lower for w in ["peer-reviewed", "research", "data", "official"]):
        indicators.append("References credible sources or empirical data")
    if any(w in text_lower for w in ["according to", "published in", "confirmed by"]):
        indicators.append("Uses proper attribution to identifiable sources")

    if not indicators:
        indicators.append("ML model classification based on TF-IDF text pattern analysis")
        indicators.append("Logistic regression feature weight analysis of word n-grams")

    risk_map = {"Misinformation": "High" if confidence > 75 else "Medium",
                "Trusted": "Low"}

    summary = (
        f"The content has been classified as '{status}' with {confidence}% confidence. "
        f"[Note: OpenAI services are currently unavailable. Using offline ML fallback.] "
        f"This classification is based on machine learning analysis of textual patterns, "
        f"language style, source credibility indicators, and content signals. "
    )
    if status == "Misinformation":
        summary += "The text exhibits characteristics commonly associated with misleading content, including unverified claims and manipulative language patterns."
    else:
        summary += "The text aligns with credible reporting standards, using measured language and referencing identifiable sources."

    return {
        "summary": summary,
        "indicators": indicators[:5],
        "risk_level": risk_map.get(status, "Medium"),
        "recommendation": (
            "Cross-reference this information with multiple credible sources before sharing. "
            "Be cautious of content that tries to provoke strong emotional reactions."
        ) if status == "Misinformation" else (
            "This content appears to align with credible reporting standards. "
            "As always, verify with additional sources for complete understanding."
        ),
    }


# ── Routes ───────────────────────────────────────────────────────────────

@app.get("/")
def serve_index():
    resp = FileResponse(os.path.join(FRONTEND_DIR, "index1.html"))
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


@app.get("/style.css")
def serve_css():
    resp = FileResponse(os.path.join(FRONTEND_DIR, "style.css"))
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return resp


@app.get("/favicon.ico")
def serve_favicon():
    """Return empty 204 to silence browser favicon 404 errors."""
    return Response(status_code=204)


@app.post("/analyze")
def analyze(post: PostRequest):
    try:
        text = post.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="No content provided")
        platform = post.platform

        # ── URL detection & scraping ─────────────────────────────────────
        url_found = extract_url(text)
        scraped_text = ""
        url_skipped = False
        if url_found:
            scraped_text = scrape_url(url_found)
            if not scraped_text and is_unscrapable(url_found):
                url_skipped = True

        analysis_text = scraped_text if scraped_text else text

        # Prevent predicting on just an unscrapable URL alone
        if analysis_text.strip() == url_found and url_skipped:
            raise HTTPException(status_code=400, detail=f"Cannot automatically read content from this platform due to bot protection. Please copy and paste the actual text of the post instead of just the link.")

        # ── ML prediction ────────────────────────────────────────────────
        X = vectorizer.transform([analysis_text])
        prediction = model.predict(X)[0]
        prob = model.predict_proba(X)[0]

        if prediction == 1:
            status = "Misinformation"
            confidence = round(prob[1] * 100, 2)
        else:
            status = "Trusted"
            confidence = round(prob[0] * 100, 2)

        # ── Analysis factors for radar chart ─────────────────────────────
        raw_prob = prob[1] if prediction == 1 else prob[0]
        factors = compute_factors(analysis_text, raw_prob, status)

        # ── AI Explanation ───────────────────────────────────────────────
        explanation = get_ai_explanation(analysis_text, status, confidence, platform)

        # ── Save ─────────────────────────────────────────────────────────
        record = {
            "text": text[:500],
            "scraped": bool(scraped_text),
            "url": url_found or "",
            "platform": platform,
            "status": status,
            "confidence": confidence,
            "explanation": explanation,
            "analysis_text": analysis_text[:500],
            "factors": factors,
            "timestamp": datetime.now().isoformat(),
        }
        save_record(record)

        return {
            "status": status,
            "confidence": confidence,
            "explanation": explanation,
            "url_detected": url_found or "",
            "scraped": bool(scraped_text),
            "url_skipped": url_skipped,
            "analysis_text": analysis_text[:800],
            "factors": factors,
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Analyze error: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.get("/history")
def history(
    platform: str = Query(None),
    status: str = Query(None),
    search: str = Query(None),
    limit: int = Query(100),
):
    records = get_all_records()

    if platform and platform != "All":
        records = [r for r in records if r.get("platform") == platform]
    if status and status != "All":
        records = [r for r in records if r.get("status") == status]
    if search:
        search_lower = search.lower()
        records = [r for r in records if search_lower in r.get("text", "").lower()]

    return records[:limit]


@app.get("/dashboard")
def dashboard():
    records = get_all_records()

    total = len(records)
    misinfo = sum(1 for r in records if r.get("status") == "Misinformation")
    trusted = total - misinfo
    trust_rate = round((trusted / total) * 100, 1) if total > 0 else 0

    # Platform breakdown
    platforms = {}
    for r in records:
        p = r.get("platform", "Unknown")
        platforms[p] = platforms.get(p, 0) + 1

    # Recent 5
    recent = []
    for r in records[:5]:
        entry = {
            "text": r.get("text", ""),
            "platform": r.get("platform", ""),
            "status": r.get("status", ""),
            "confidence": r.get("confidence", 0),
            "timestamp": r.get("timestamp", ""),
        }
        expl = r.get("explanation", {})
        if isinstance(expl, dict):
            entry["explanation"] = expl.get("summary", "")
        else:
            entry["explanation"] = str(expl)
        recent.append(entry)

    return {
        "total": total,
        "misinformation": misinfo,
        "trusted": trusted,
        "trust_rate": trust_rate,
        "platforms": platforms,
        "recent": recent,
    }


@app.get("/dashboard/trends")
def dashboard_trends():
    """Return daily analysis counts for the past 7 days."""
    records = get_all_records()
    today = datetime.now().date()
    days = [(today - timedelta(days=i)) for i in range(6, -1, -1)]

    day_counts = {d.isoformat(): {"trusted": 0, "misinformation": 0} for d in days}

    for r in records:
        try:
            ts = r.get("timestamp", "")
            rd = datetime.fromisoformat(ts).date()
            key = rd.isoformat()
            if key in day_counts:
                if r.get("status") == "Misinformation":
                    day_counts[key]["misinformation"] += 1
                else:
                    day_counts[key]["trusted"] += 1
        except Exception:
            pass

    labels = [d.strftime("%b %d") for d in days]
    trusted_data = [day_counts[d.isoformat()]["trusted"] for d in days]
    misinfo_data = [day_counts[d.isoformat()]["misinformation"] for d in days]

    return {
        "labels": labels,
        "trusted": trusted_data,
        "misinformation": misinfo_data,
    }


# ── Entry Point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Cross-Platform Misinformation Detector...")
    print("📡 Server running at: http://localhost:8000")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)