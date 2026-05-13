"""
SEC Sentiment Analyzer — Backend Flask
Modelo : Qwen/Qwen2-0.5B  (mismo que el notebook)
Método : Zero-shot por logits  (igual que score() del notebook)
         Compara P(" positive") vs P(" negative") en el último token
Soporte: PDF y TXT · Detección automática de secciones SEC
"""

import io, re
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

try:
    import pdfplumber
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

app = Flask(__name__, static_folder=".")
CORS(app)

# ── Cargar modelo (igual que el notebook: Qwen2-0.5B base) ───────────────────
MODEL_NAME = "Qwen/Qwen2-0.5B"
print(f"[SEC] Cargando {MODEL_NAME} …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model     = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
model.eval()

# Token IDs de " positive" y " negative"  (del notebook: 6785 y 8225)
POSITIVE_ID = tokenizer.encode(" positive")[0]   # 6785
NEGATIVE_ID = tokenizer.encode(" negative")[0]   # 8225
print(f"[SEC] Modelo listo ✓  |  positive_id={POSITIVE_ID}  negative_id={NEGATIVE_ID}")

# ── Secciones SEC a detectar ─────────────────────────────────────────────────
SEC_SECTIONS = {
    "Item 1 – Business":                  r"item\s*1(?!\s*a|\s*b)[.\-\s]*business",
    "Item 1A – Risk Factors":             r"item\s*1\s*a[.\-\s]*risk\s+factor",
    "Item 1B – Unresolved Comments":      r"item\s*1\s*b[.\-\s]*unresolved",
    "Item 2 – Properties":                r"item\s*2[.\-\s]*propert",
    "Item 3 – Legal Proceedings":         r"item\s*3[.\-\s]*legal",
    "Item 5 – Market for Stock":          r"item\s*5[.\-\s]*market",
    "Item 6 – Selected Financial Data":   r"item\s*6[.\-\s]*selected",
    "Item 7 – MD&A":                      r"item\s*7(?!\s*a)[.\-\s]*management",
    "Item 7A – Quantitative Disclosures": r"item\s*7\s*a[.\-\s]*quantitative",
    "Item 8 – Financial Statements":      r"item\s*8[.\-\s]*financial\s+state",
    "Item 9A – Controls & Procedures":    r"item\s*9\s*a[.\-\s]*control",
}

# ── Utilidades ────────────────────────────────────────────────────────────────
def extract_text_pdf(file_bytes: bytes) -> str:
    if not PDF_SUPPORT:
        raise RuntimeError("pdfplumber no instalado. Ejecuta: pip install pdfplumber")
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        return "\n".join(p.extract_text() or "" for p in pdf.pages)


def detect_sections(text: str) -> dict:
    """Detecta secciones SEC y devuelve {nombre: contenido}."""
    lower = text.lower()
    hits  = []
    for name, pattern in SEC_SECTIONS.items():
        for m in re.finditer(pattern, lower):
            hits.append((m.start(), name))

    if not hits:
        return {"Documento completo": text}

    hits.sort(key=lambda x: x[0])
    # una sola ocurrencia por sección
    seen, unique = set(), []
    for pos, name in hits:
        if name not in seen:
            seen.add(name)
            unique.append((pos, name))

    sections = {}
    for i, (pos, name) in enumerate(unique):
        end     = unique[i + 1][0] if i + 1 < len(unique) else len(text)
        content = text[pos:end].strip()
        if len(content) > 100:
            sections[name] = content

    return sections if sections else {"Documento completo": text}


def truncate(text: str, max_chars: int = 1500) -> str:
    """Recorta el texto para que quepa cómodamente en el modelo."""
    return text[:max_chars] + ("…" if len(text) > max_chars else "")


def score_section(text: str) -> dict:
    """
    Replica EXACTA de score() del notebook:
    - Construye el prompt  "Is the following SEC filing section positive or negative? Text: {text} Answer:"
    - Toma los logits del ÚLTIMO token
    - Compara logit[POSITIVE_ID] vs logit[NEGATIVE_ID]
    - Además calcula probabilidades softmax de los 4 labels: positive/negative/neutral/mixed
    """
    snippet = truncate(text)
    prompt  = (
        "Question: Is the following SEC filing section "
        "positive or negative about the company's financial outlook?\n"
        f"Section: {snippet} Answer:"
    )

    input_ids    = tokenizer(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        final_logits = model(input_ids).logits[0, -1]   # último token, igual que el notebook

    # ── Clasificación binaria (método del notebook) ──────────────────────────
    pos_logit = final_logits[POSITIVE_ID].item()
    neg_logit = final_logits[NEGATIVE_ID].item()
    binary    = "positive" if pos_logit > neg_logit else "negative"

    # ── Probabilidades de los 4 tokens de sentimiento ────────────────────────
    neutral_id = tokenizer.encode(" neutral")[0]
    mixed_id   = tokenizer.encode(" mixed")[0]

    ids      = [POSITIVE_ID, NEGATIVE_ID, neutral_id, mixed_id]
    labels   = ["positive",  "negative",  "neutral",  "mixed"]
    selected = torch.tensor([final_logits[i] for i in ids])
    probs    = torch.softmax(selected, dim=0)

    scores = {label: round(prob.item() * 100, 1)
              for label, prob in zip(labels, probs)}

    # ── Sentimiento final: el de mayor probabilidad entre los 4 ─────────────
    best = max(scores, key=scores.get)

    return {
        "sentiment":    best,
        "binary":       binary,          # método notebook (solo +/-)
        "scores":       scores,          # probabilidades % de los 4 labels
        "pos_logit":    round(pos_logit, 3),
        "neg_logit":    round(neg_logit, 3),
        "word_count":   len(text.split()),
        "char_count":   len(text),
    }


# ── Almacén en memoria (local, instancia única) ───────────────────────────────
store = {"sections": {}, "filename": ""}


# ── Rutas ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No se envió ningún archivo"}), 400

    f        = request.files["file"]
    filename = f.filename
    raw      = f.read()

    try:
        if filename.lower().endswith(".pdf"):
            text = extract_text_pdf(raw)
        elif filename.lower().endswith(".txt"):
            text = raw.decode("utf-8", errors="replace")
        else:
            return jsonify({"error": "Solo se aceptan archivos PDF o TXT"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    sections = detect_sections(text)
    store["sections"] = sections
    store["filename"] = filename

    return jsonify({
        "filename":    filename,
        "total_words": len(text.split()),
        "total_chars": len(text),
        "sections": [
            {"name": k, "word_count": len(v.split()), "char_count": len(v)}
            for k, v in sections.items()
        ],
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    data    = request.get_json(force=True)
    section = data.get("section", "")

    if not store["sections"]:
        return jsonify({"error": "Primero sube un archivo."}), 400
    if section not in store["sections"]:
        return jsonify({"error": f"Sección '{section}' no encontrada."}), 404

    try:
        result = score_section(store["sections"][section])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5001)
