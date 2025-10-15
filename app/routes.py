import os
import re
from flask import Blueprint, render_template, request
import spacy
from PyPDF2 import PdfReader
import docx
from spacy.matcher import PhraseMatcher

main = Blueprint('main', __name__)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load SpaCy model
nlp = spacy.load("en_core_web_sm")  # Replace with legal-specific model if available

# Clause keywords
CLAUSE_KEYWORDS = {
    "Termination": ["termination", "breach", "cease", "cure", "effect of termination",
                    "return or destroy", "expiration of this agreement"],
    "Confidentiality": ["confidential", "non-disclosure", "PHI", "protected health information",
                        "subcontractors", "limited access", "restricted access"],
    "Limitation of Liability": ["indemnify", "liability", "fines", "penalties", "attorneys’ fees", "losses"],
    "Payment": ["reimbursement", "fees", "costs incurred", "on demand", "payment"],
    "Dispute Resolution": ["dispute", "mediation", "arbitration", "exclusive jurisdiction", "court"],
    "Data Subject Rights": ["access request", "data subject rights", "individual rights",
                            "right to request", "right to correct", "right to delete"],
    "Security": ["technical measures", "organizational measures", "risk assessment",
                 "security", "safeguards", "administrative safeguards",
                 "physical safeguards", "technical safeguards"],
    "Audit": ["audit", "inspection", "demonstrate compliance", "records access"]
}

# Risk keywords
RISK_KEYWORDS = {
    "HIPAA": ["protected health information", "PHI", "breach of unsecured PHI",
              "health information", "patient data", "HIPAA Rules", "subpart C",
              "notification of breach", "covered entity", "business associate"],
    "GDPR": ["personal data", "data subject", "processing", "controller",
             "processor", "consent", "data protection law", "article 32"]
}

# Legal entity phrases
LEGAL_PHRASES = ["Company Personal Data", "Contracted Processor", "Subprocessor", "Data Protection Laws"]

phrase_matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
patterns = [nlp(text) for text in LEGAL_PHRASES]
phrase_matcher.add("LEGAL", None, *patterns)

# --- Text extraction ---
def extract_text(file_path):
    text = ""
    if file_path.endswith(".pdf"):
        reader = PdfReader(file_path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    elif file_path.endswith(".docx"):
        doc = docx.Document(file_path)
        for para in doc.paragraphs:
            if para.text:
                text += para.text + "\n"
    return text or ""

# --- Preprocess text ---
def preprocess_text(text):
    text = re.sub(r'\s+', ' ', text)  # remove extra spaces
    text = re.sub(r'(\d+)\.(\d+)(?!\.)', r'\1.\2.', text)  # normalize numbered clauses
    return text.strip()

# --- Robust sentence splitting ---
def split_sentences(text):
    if not text:
        return []
    # Split by numbered clauses or periods followed by space
    pattern = r'(?=\d+(\.\d+)*\s)|(?<=\.)\s+'
    parts = re.split(pattern, text)
    # Filter out None and empty strings safely
    sentences = [s.strip() for s in parts if s and isinstance(s, str) and s.strip()]
    return sentences


# --- Keyword matching with fuzzy support ---
def keyword_in_sentence(sentence, keywords):
    sentence_lower = sentence.lower()
    for kw in keywords:
        # Use word boundary and ignore minor variations
        if re.search(r'\b' + re.escape(kw.lower()) + r'\b', sentence_lower):
            return True
    return False

# --- Extract custom legal entities ---
def extract_custom_entities(doc):
    entities = set()
    matches = phrase_matcher(doc)
    for match_id, start, end in matches:
        span = doc[start:end]
        entities.add(f"{span.text} — LEGAL")
    return entities

# --- Detect clauses and risks ---
def detect_clauses_and_risks(text):
    text = preprocess_text(text)
    sentences = split_sentences(text)
    results = {}

    noisy_labels = {"CARDINAL", "WORK_OF_ART", "LAW", "PRODUCT", "ORDINAL"}  # filter out

    for sent_text in sentences:
        doc = nlp(sent_text)
        for clause, keywords in CLAUSE_KEYWORDS.items():
            if keyword_in_sentence(sent_text, keywords):
                if clause not in results:
                    results[clause] = {"sentences": [], "entities": set(), "risks": set()}
                results[clause]["sentences"].append(sent_text)

                # spaCy entities
                for ent in doc.ents:
                    if ent.label_ not in noisy_labels:
                        results[clause]["entities"].add(f"{ent.text} — {ent.label_}")

                # Custom legal phrases
                results[clause]["entities"].update(extract_custom_entities(doc))

                # Detect risks
                for risk, risk_keys in RISK_KEYWORDS.items():
                    if keyword_in_sentence(sent_text, risk_keys):
                        results[clause]["risks"].add(risk)

    # Convert sets to sorted lists
    for clause in results:
        results[clause]["sentences"] = sorted(results[clause]["sentences"])
        results[clause]["entities"] = sorted(list(results[clause]["entities"]))
        results[clause]["risks"] = sorted(list(results[clause]["risks"]))

    return results

# --- Flask route ---
@main.route("/", methods=["GET", "POST"])
def home():
    output = None
    message = ""
    if request.method == "POST":
        if "file" not in request.files:
            message = "No file part"
        else:
            file = request.files["file"]
            if file.filename == "":
                message = "No selected file"
            else:
                filepath = os.path.join(UPLOAD_FOLDER, file.filename)
                file.save(filepath)
                text = extract_text(filepath)
                output = detect_clauses_and_risks(text)
                if not output:
                    message = "No clauses or risks detected in the file."
    return render_template("index.html", output=output, message=message)
