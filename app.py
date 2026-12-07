"""
Setup:
  1. python -m venv .venv && .venv\\Scripts\\activate
  2. pip install -r requirements.txt
  3. Copy .env.example to .env and set GEMINI_API_KEY.
  4. python app.py, then open http://127.0.0.1:5000

The assessment is educational and is not a diagnosis. In production, add an
authenticated clinical review layer, logging controls, and medical governance.
"""
import json
import os
from urllib.parse import quote_plus

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from pydantic import BaseModel, Field

load_dotenv()
app = Flask(__name__)


class OptionQuestion(BaseModel):
    status: str = "question"
    question: str
    question_type: str = Field(pattern="^(single_choice|multi_choice|scale_1_to_10)$")
    options: list[str] = Field(min_length=3, max_length=5)
    rationale: str = ""


class Condition(BaseModel):
    name: str
    match_percentage: int = Field(ge=1, le=99)
    explanation: str
    matching_symptoms: list[str]
    red_flags: list[str]


class OTC(BaseModel):
    name: str
    purpose: str
    general_adult_dosage_note: str


class Completion(BaseModel):
    status: str = "complete"
    urgency_level: str
    patient_summary: str
    possible_conditions: list[Condition]
    recommended_otc_generics: list[OTC]


class TriageResponse(BaseModel):
    """Single structured-output contract used by Gemini for both states."""
    status: str
    question: str | None = None
    question_type: str | None = None
    options: list[str] = []
    rationale: str = ""
    urgency_level: str | None = None
    patient_summary: str | None = None
    possible_conditions: list[Condition] = []
    recommended_otc_generics: list[OTC] = []


DEMO_QUESTIONS = [
    ("How long have you had this symptom, and how has it changed?", "single_choice", ["Less than 24 hours", "1–3 days", "4–7 days", "More than a week"]),
    ("How would you describe the intensity today?", "scale_1_to_10", ["2 · Mild", "4 · Noticeable", "6 · Disruptive", "8 · Severe", "10 · Extreme"]),
    ("Which associated symptoms are present?", "multi_choice", ["Fever or chills", "Fatigue", "Nausea", "Congestion", "None of these"]),
    ("Is there anything that reliably triggers or relieves it?", "single_choice", ["Activity", "Food or position", "Seasonal exposure", "Nothing specific"]),
    ("Do you have any relevant medical conditions or take regular medicines?", "single_choice", ["No known conditions", "A chronic condition", "Regular medicines", "Prefer to discuss with a clinician"]),
]


def demo_completion(info, history):
    symptom = (info.get("primary_symptom") or "your symptom").strip()
    return Completion(
        patient_summary=f"A {info.get('age', 'adult')} year-old {info.get('sex', 'patient')} reports {symptom.lower()} with the context provided during this intake. This summary is educational and should be reviewed by a qualified clinician.",
        urgency_level="Self-Care / Routine",
        possible_conditions=[
            Condition(name="Likely uncomplicated irritation or inflammation", match_percentage=76, explanation="The pattern may fit a common, self-limited inflammatory process when symptoms are mild and no red flags are present.", matching_symptoms=[symptom.title(), "Recent onset", "No severe systemic symptoms"], red_flags=["Rapid worsening", "Difficulty breathing", "Fainting"]),
            Condition(name="Common viral syndrome", match_percentage=58, explanation="Many everyday symptoms occur alongside short viral illnesses and improve with rest, fluids, and time.", matching_symptoms=["Fatigue", "Recent exposure", "Variable intensity"], red_flags=["Persistent high fever", "Confusion", "Dehydration"]),
            Condition(name="Allergic or environmental trigger", match_percentage=41, explanation="Exposure-linked symptoms can reflect a seasonal or indoor allergen, especially when they fluctuate.", matching_symptoms=["Trigger-related changes", "Intermittent symptoms"], red_flags=["Facial swelling", "Wheezing", "Severe rash"]),
        ],
        recommended_otc_generics=[
            OTC(name="Acetaminophen", purpose="General pain or fever relief", general_adult_dosage_note="Follow the package label; avoid duplicate acetaminophen products and ask a clinician if you have liver disease."),
            OTC(name="Oral Rehydration Salts", purpose="Replace fluids and electrolytes", general_adult_dosage_note="Prepare exactly as directed on the product label and sip frequently; seek care for ongoing vomiting or dehydration."),
        ],
    ).model_dump()


def gemini_next_step(payload):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=key)
        prompt = """You are a cautious symptom-intake assistant. Return ONLY JSON matching the supplied schema. Ask one useful question at a time; after 5 history items complete the assessment. Never claim certainty, never recommend prescription drugs, and always account for red flags. Patient context and conversation history follow:\n""" + json.dumps(payload)
        response = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt, config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=TriageResponse))
        structured = TriageResponse.model_validate_json(response.text)
        return structured.model_dump(exclude_none=True)
    except Exception:
        return None


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/next-step")
def next_step():
    payload = request.get_json(silent=True) or {}
    history = payload.get("history", [])
    ai = gemini_next_step(payload)
    if ai:
        if ai.get("status") == "complete" and not ai.get("recommended_otc_generics"):
            ai["recommended_otc_generics"] = demo_completion(payload.get("info", {}), history)["recommended_otc_generics"]
        return jsonify(ai)
    if len(history) < len(DEMO_QUESTIONS):
        q, qtype, options = DEMO_QUESTIONS[len(history)]
        return jsonify(OptionQuestion(question=q, question_type=qtype, options=options, rationale="One more focused detail will make the care summary more useful.").model_dump())
    return jsonify(demo_completion(payload.get("info", {}), history))


def label_snippet(record, field):
    value = record.get(field, ["No FDA label excerpt was available."])
    text = value[0] if isinstance(value, list) else value
    return " ".join(str(text).split())[:560]


@app.post("/api/enrich-medications")
def enrich_medications():
    items = (request.get_json(silent=True) or {}).get("medications", [])
    enriched = []
    for item in items:
        name = item.get("name", "") if isinstance(item, dict) else str(item)
        record = {}
        try:
            url = "https://api.fda.gov/drug/label.json"
            res = requests.get(url, params={"search": f'openfda.generic_name:"{name}"', "limit": 1}, timeout=4)
            if res.ok and res.json().get("results"):
                record = res.json()["results"][0]
        except requests.RequestException:
            pass
        q = quote_plus(name)
        enriched.append({**item, "fda": {"dosage_and_administration": label_snippet(record, "dosage_and_administration"), "warnings": label_snippet(record, "warnings"), "indications_and_usage": label_snippet(record, "indications_and_usage")}, "links": {"1mg_url": f"https://www.1mg.com/search/all?name={q}", "pharmeasy_url": f"https://pharmeasy.in/search/all?name={q}", "amazon_pharmacy_url": f"https://www.amazon.in/s?k={q}+medicine"}})
    return jsonify({"medications": enriched})


if __name__ == "__main__":
    app.run(debug=True)
