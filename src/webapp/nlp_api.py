"""
Flask API for Natural Language Processing of campus navigation queries.
Exposes route-finding (text), course/building lookup, and voice transcription to the frontend.
"""

import os as _os
import re
import subprocess
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, request
from flask_cors import CORS
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import spacy

app = Flask(__name__)
CORS(app)

# ── Building Concepts ─────────────────────────────────────────────────────────
BUILDING_CONCEPTS = {
    "LA": ["loeb building", "loeb a", "social sciences", "loeb"],
    "AR": ["loeb building", "loeb"],
    "SA": ["southam hall", "kailash mital theatre", "kailash mital theater", "southam"],
    "TB": ["tory building", "registrar office", "tory"],
    "TD": ["tory building"],
    "PA": ["paterson hall", "languages", "paterson"],
    "ML": ["macodrum library", "library", "books", "study", "quiet zone", "lib"],
    "NN": ["nideyinàn", "unicentre", "university centre", "university center", "food court", "starbucks", "uc"],
    "AC": ["athletics", "athletics building"],
    "GY": ["gym", "workout", "fitness", "pool"],
    "MC": ["minto centre", "minto center", "minto case", "engineering case", "minto"],
    "ME": ["mackenzie building", "engineering", "trains", "mackenzie"],
    "AA": ["architecture building", "design", "architecture"],
    "IH": ["ice house", "hockey"],
    "CB": ["canal building", "canal"],
    "HP": ["herzberg laboratories", "herzberg", "math building", "physics", "science"],
    "AT": ["azrieli theatre", "azrieli theater", "lecture hall"],
    "AP": ["azrieli pavilion"],
    "DT": ["dunton tower", "tower", "tallest building", "dunton"],
    "RB": ["richcraft hall", "river building", "journalism", "richcraft"],
    "SC": ["steacie building", "chemistry", "steacie"],
    "HS": ["health science", "health sciences building", "health sciences", "health"],
    "NI": ["nicol building", "bridgehead", "business school", "sprott", "nicol"],
    "SP": ["st patricks building", "st pats", "art gallery", "st patrick", "st patrick's"],
    "RO": ["robertson hall", "admin", "admissions", "pigiarvik"],
    "AH": ["alumni hall"],
    "SR": ["social sciences research"],
    "HC": ["human computer interaction", "hci"],
    "VS": ["visualization and simulation"],
    "NB": ["nesbitt building"],
    "NW": ["national wildlife research centre", "wildlife centre"],
    "MB": ["maintenance building"],
    "AF": ["fieldhouse"],
    "FR": ["ferrier"],
    "TT": ["cttc"],
    "TC": ["tennis centre"],
    # Residences
    "FH": ["frontenac house"],
    "GH": ["glengarry house"],
    "GR": ["grenville", "grenville house"],
    "LH": ["lanark house"],
    "LE": ["leeds house"],
    "PH": ["prescott house"],
    "LX": ["lennox", "lennox addington", "lennox and addington"],
    "RH": ["renfrew house"],
    "RU": ["russell house"],
    "RI": ["rideau river residence"],
    "SD": ["stormont dundas", "stormont house", "dundas house"],
    # Parking
    "PG": ["parking garage"],
    "PK": ["parking"],
    "P1": ["parking lot 1", "p1"],
    "P3": ["parking lot 3", "p3"],
    "P4": ["parking lot 4", "p4"],
    "P5": ["parking lot 5", "p5"],
    "P6": ["parking lot 6", "p6"],
    "P7": ["parking lot 7", "p7"],
}

# Building ID → canonical display name used in course CSV `building` column
BUILDING_NAME_MAP = {
    "AT": "Azrieli Theatre",
    "TB": "Tory Building",
    "LA": "Loeb Building",
    "HP": "Herzberg Laboratories",
    "MC": "Minto Centre",
    "NN": "Nideyinàn",
    "ME": "Mackenzie Building",
    "DT": "Dunton Tower",
    "NI": "Nicol Building",
    "ML": "MacOdrum Library",
    "SA": "Southam Hall",
    "PA": "Paterson Hall",
    "RB": "Richcraft Hall",
    "SC": "Steacie Building",
    "HS": "Health Science Building",
    "CB": "Canal Building",
    "SP": "St. Patrick's Building",
    "AA": "Architecture Building",
    "RO": "Robertson Hall",
}

# ── AI model loading ───────────────────────────────────────────────────────────
print("Loading AI Models... (This takes a few seconds)")
nlp = spacy.load("en_core_web_sm")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

print("Indexing Building Concepts...")
_building_ids: list[str] = []
_building_vectors: list = []
for b_id, phrases in BUILDING_CONCEPTS.items():
    for phrase in phrases:
        _building_ids.append(b_id)
        _building_vectors.append(embedder.encode(phrase))
building_matrix = np.array(_building_vectors)

# ── Course database ────────────────────────────────────────────────────────────
_HERE = _os.path.dirname(_os.path.abspath(__file__))          # src/webapp/
_PROJECT_ROOT = _os.path.dirname(_os.path.dirname(_HERE))     # project root
_COURSE_ROOT = _os.path.join(_PROJECT_ROOT, 'data', 'courses')

print("Loading Course Schedule Data...")
try:
    _df1 = pd.read_csv(_os.path.join(_COURSE_ROOT, 'fall2025', 'carleton_courses_clean_20260329_111105.csv'))
    _df2 = pd.read_csv(_os.path.join(_COURSE_ROOT, 'winter2026', 'carleton_courses_clean_20260329_110354.csv'))
    course_df = pd.concat([_df1, _df2], ignore_index=True)
    print(f"  Loaded {len(course_df)} course sessions.")
except Exception as e:
    print(f"  Warning – course data unavailable: {e}")
    course_df = pd.DataFrame()

print("Indexing courses for semantic search...")
_unique_courses: list[dict] = []
_course_matrix: np.ndarray | None = None

if not course_df.empty:
    _udf = course_df.drop_duplicates(subset=['course_code', 'title']).reset_index(drop=True)
    _cvecs = []
    for _, row in _udf.iterrows():
        desc = str(row.get('description', '') or '')
        phrase = f"{row['title']} {desc}".lower()
        _unique_courses.append({"course_code": row['course_code'], "title": row['title']})
        _cvecs.append(embedder.encode(phrase))
    if _cvecs:
        _course_matrix = np.array(_cvecs)
        print(f"  Indexed {len(_unique_courses)} unique courses.")

print("NLP API Ready!")


# ── Navigation helpers (text-based route parsing) ─────────────────────────────

def get_best_match(text_chunk):
    """Find the best matching building for a text phrase using semantic similarity."""
    chunk_vec = embedder.encode(text_chunk).reshape(1, -1)
    scores = cosine_similarity(chunk_vec, building_matrix)[0]
    best_idx = np.argmax(scores)
    best_score = scores[best_idx]
    if best_score > 0.65:
        return _building_ids[best_idx], best_score
    return None, 0


def parse_route(user_input):
    """Parse natural language input to extract start and end buildings."""
    doc = nlp(user_input)
    potential_hits = []
    processed_texts = set()

    candidates = list(doc.noun_chunks)
    for token in doc:
        if not token.is_stop and not token.is_punct:
            candidates.append(token)

    for item in candidates:
        text = item.text.lower().strip()
        clean_text = text.replace("the ", "").replace("a ", "").replace("my ", "")
        if clean_text in ["i", "me", "us", "you", "place", "location", "route", "way", "campus"]:
            continue
        if clean_text in processed_texts:
            continue
        processed_texts.add(clean_text)

        b_id, score = get_best_match(clean_text)
        if b_id:
            start_pos = item.start_char if hasattr(item, 'start_char') else item.idx
            potential_hits.append({"id": b_id, "text": clean_text, "score": score, "pos": start_pos})

    unique_hits = []
    seen_ids = set()
    potential_hits.sort(key=lambda x: x['score'], reverse=True)
    for hit in potential_hits:
        if hit['id'] not in seen_ids:
            unique_hits.append(hit)
            seen_ids.add(hit['id'])
    unique_hits.sort(key=lambda x: x['pos'])

    if not unique_hits:
        return {"error": "No buildings identified in your query."}

    start_node = None
    end_node = None

    for hit in unique_hits:
        token_idx = 0
        for token in doc:
            if token.idx == hit['pos']:
                token_idx = token.i
                break
        role = "UNKNOWN"
        for i in range(1, 4):
            if token_idx - i < 0:
                break
            prev_word = doc[token_idx - i].text.lower()
            if prev_word in ["from", "start", "leaving", "at"]:
                role = "START"
                break
            if prev_word in ["to", "towards", "into", "head", "visit"]:
                role = "END"
                break
        if role == "UNKNOWN":
            for i in range(1, 3):
                if token_idx + i >= len(doc):
                    break
                next_word = doc[token_idx + i].text.lower()
                if next_word in ["to", "towards", "into"]:
                    role = "START"
                    break
        if role == "START":
            start_node = hit['id']
        if role == "END":
            end_node = hit['id']

    if len(unique_hits) == 2:
        if not start_node and not end_node:
            start_node = unique_hits[0]['id']
            end_node = unique_hits[1]['id']
        elif start_node and not end_node:
            for h in unique_hits:
                if h['id'] != start_node:
                    end_node = h['id']
        elif end_node and not start_node:
            for h in unique_hits:
                if h['id'] != end_node:
                    start_node = h['id']

    if not start_node:
        start_node = "CURRENT_LOCATION"
    if not end_node and len(unique_hits) == 1:
        end_node = unique_hits[0]['id']

    return {
        "start": start_node,
        "end": end_node,
        "tunnel_mode": "tunnel" in user_input.lower(),
    }


# ── Course helpers ─────────────────────────────────────────────────────────────

def _check_building_intent(text: str) -> str | None:
    """Return building ID if the text contains any building alias (Whisper-safe)."""
    clean = re.sub(r'[.,?!]', '', text.lower())
    for b_id, aliases in BUILDING_CONCEPTS.items():
        for alias in aliases:
            if re.search(r'\b' + re.escape(alias) + r'\b', clean):
                return b_id
    return None


def _check_course_code(text: str) -> str | None:
    """Detect Carleton-style course codes like COMP 3000 or sysc3303."""
    m = re.search(r'\b([A-Za-z]{4})\s*(\d{4})\b', text)
    return f"{m.group(1).upper()} {m.group(2)}" if m else None


def _courses_in_building(b_id: str) -> list[dict]:
    """Return up to 20 deduplicated course sessions for a building ID."""
    if course_df.empty:
        return []
    full_name = BUILDING_NAME_MAP.get(b_id, "")
    if not full_name:
        return []
    rows = course_df[course_df['building'].str.contains(full_name, case=False, na=False)]
    if rows.empty:
        return []
    keep = ['course_code', 'title', 'room', 'start_time', 'end_time', 'days']
    return (rows[keep]
            .drop_duplicates(subset=['course_code', 'room', 'start_time'])
            .head(20)
            .to_dict('records'))


def _extract_topic(text: str) -> str:
    doc = nlp(text.lower())
    chunks = [c.text for c in doc.noun_chunks if not c.root.is_stop]
    return max(chunks, key=len) if chunks else text


def _best_course_match(topic: str):
    """Return (course_dict, score) for the best semantic match over all courses."""
    if _course_matrix is None or not _unique_courses:
        return None, 0.0
    vec = embedder.encode(topic).reshape(1, -1)
    scores = cosine_similarity(vec, _course_matrix)[0]
    idx = int(np.argmax(scores))
    score = float(scores[idx])
    return (_unique_courses[idx], score) if score > 0.35 else (None, score)


def _building_id_from_name(name: str) -> str | None:
    """Reverse-lookup building ID from a (potentially partial) building name."""
    nl = name.lower()
    name_to_id = {v.lower(): k for k, v in BUILDING_NAME_MAP.items()}
    if nl in name_to_id:
        return name_to_id[nl]
    for full, bid in name_to_id.items():
        if full in nl or nl in full:
            return bid
    return None


def _parse_voice_intent(transcription: str) -> dict:
    """
    Determine the user's intent from a Whisper transcription and return a combined
    response dict with course/building info AND pathfinding start/end fields.
    Priority: building name > exact course code > semantic topic > navigation.
    """
    # 1 – Explicit building mention
    b_id = _check_building_intent(transcription)
    if b_id:
        return {
            "intent_type": "building_scan",
            "building_id": b_id,
            "building_name": BUILDING_NAME_MAP.get(b_id, b_id),
            "courses_inside": _courses_in_building(b_id),
            "start": "CURRENT_LOCATION",
            "end": b_id,
            "tunnel_mode": "tunnel" in transcription.lower(),
        }

    # 2 – Exact course code (e.g. "COMP 3000")
    code = _check_course_code(transcription)
    if code and not course_df.empty:
        rows = course_df[course_df['course_code'] == code]
        if not rows.empty:
            title = rows.iloc[0]['title']
            locs = (rows[['building', 'room', 'start_time', 'end_time', 'days']]
                    .drop_duplicates().head(5).to_dict('records'))
            dest_id = _building_id_from_name(locs[0]['building']) if locs else ""
            return {
                "intent_type": "course_hop",
                "extracted_topic": code,
                "matched_course": {"course_code": code, "title": title},
                "locations": locs,
                "building_id": dest_id or "",
                "start": "CURRENT_LOCATION",
                "end": dest_id or "",
                "tunnel_mode": False,
            }

    # 3 – Semantic topic match ("I want to learn about machine learning")
    topic = _extract_topic(transcription)
    course, score = _best_course_match(topic)
    if course and not course_df.empty:
        locs = (course_df[course_df['course_code'] == course['course_code']]
                [['building', 'room', 'start_time', 'end_time', 'days']]
                .drop_duplicates().head(5).to_dict('records'))
        dest_id = _building_id_from_name(locs[0]['building']) if locs else ""
        return {
            "intent_type": "course_hop",
            "extracted_topic": topic,
            "matched_course": course,
            "course_confidence": round(score * 100, 1),
            "locations": locs,
            "building_id": dest_id or "",
            "start": "CURRENT_LOCATION",
            "end": dest_id or "",
            "tunnel_mode": False,
        }

    # 4 – Fallback: pure navigation ("take me from loeb to the gym")
    nav = parse_route(transcription)
    if "error" not in nav:
        return {"intent_type": "navigation", **nav}

    return {"error": "Could not understand. Try saying a building name, a course code, or a topic."}


# ── Whisper (lazy-loaded on first voice request) ───────────────────────────────
_WHISPER_PATH = _os.path.join(_PROJECT_ROOT, 'models', 'whisper-tiny-carleton-final')
_whisper_proc = None
_whisper_model = None
_whisper_device = 'cuda' if torch.cuda.is_available() else 'cpu'


def _load_whisper():
    global _whisper_proc, _whisper_model
    if _whisper_model is not None:
        return _whisper_proc, _whisper_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    model_path = _WHISPER_PATH if _os.path.exists(_WHISPER_PATH) else 'openai/whisper-tiny'
    print(f"Loading Whisper from {model_path}…")
    _whisper_proc = WhisperProcessor.from_pretrained(model_path)
    _whisper_model = (WhisperForConditionalGeneration
                      .from_pretrained(model_path)
                      .to(_whisper_device))
    _whisper_model.eval()
    return _whisper_proc, _whisper_model


def _decode_audio(audio_bytes: bytes) -> np.ndarray:
    """Convert browser audio blob (webm/ogg) to a 16 kHz mono float32 ndarray."""
    import imageio_ffmpeg
    import soundfile as sf

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.NamedTemporaryFile(suffix='.webm', delete=False) as inp:
        inp.write(audio_bytes)
        inp_path = inp.name
    out_path = inp_path + '.wav'
    try:
        subprocess.run(
            [ff, '-y', '-i', inp_path, '-ar', '16000', '-ac', '1', '-f', 'wav', out_path],
            check=True,
            capture_output=True,
        )
        arr, _ = sf.read(out_path)
        return arr.astype(np.float32)
    finally:
        for p in (inp_path, out_path):
            if _os.path.exists(p):
                _os.unlink(p)


# ── API Endpoints ──────────────────────────────────────────────────────────────

@app.route('/parse', methods=['POST'])
def parse_query():
    """
    Text-based NLP navigation endpoint.
    Input JSON: { "query": "from loeb to the gym" }
    Returns:    { "start", "end", "tunnel_mode", "current_time", "current_day" }
    """
    data = request.get_json()
    if not data or 'query' not in data:
        return jsonify({"error": "Missing 'query' field in request"}), 400

    result = parse_route(data['query'])
    now = datetime.now()
    result['current_time'] = now.strftime("%H:%M")
    result['current_day'] = now.weekday()

    if 'error' in result:
        return jsonify(result), 400
    return jsonify(result), 200


@app.route('/voice', methods=['POST'])
def voice_transcribe():
    """
    Accept an audio blob (multipart field 'audio'), transcribe with fine-tuned Whisper,
    parse the intent, and return:
      transcription, confidence_pct, intent_type,
      (building_id / building_name / courses_inside)  OR  (matched_course / locations),
      start, end, tunnel_mode, current_time, current_day.
    """
    if 'audio' not in request.files:
        return jsonify({"error": "Missing audio file (multipart field name: 'audio')"}), 400
    audio_bytes = request.files['audio'].read()
    if not audio_bytes:
        return jsonify({"error": "Empty audio received"}), 400

    # Decode
    try:
        audio_arr = _decode_audio(audio_bytes)
    except Exception as e:
        return jsonify({"error": f"Audio decode error: {e}"}), 500

    # Transcribe
    try:
        proc, model = _load_whisper()
        feats = (proc(audio_arr, sampling_rate=16000, return_tensors='pt')
                 .input_features.to(_whisper_device))
        with torch.no_grad():
            out = model.generate(feats, return_dict_in_generate=True, output_scores=True)
        transcription = proc.decode(out.sequences[0], skip_special_tokens=True).strip()
        if out.scores:
            probs = [torch.softmax(s, dim=-1).max().item() for s in out.scores]
            confidence = round(sum(probs) / len(probs) * 100, 1)
        else:
            confidence = 0.0
    except Exception as e:
        return jsonify({"error": f"Transcription error: {e}"}), 500

    if not transcription:
        return jsonify({"error": "No speech detected in audio"}), 400

    # Parse intent
    intent = _parse_voice_intent(transcription)
    now = datetime.now()
    return jsonify({
        "transcription": transcription,
        "confidence_pct": confidence,
        "current_time": now.strftime("%H:%M"),
        "current_day": now.weekday(),
        **intent,
    }), 200


@app.route('/courses', methods=['POST'])
def courses_for_building():
    """
    Return courses for a building, sorted by relevance to the current time.
    Input JSON: { "building": "Herzberg Laboratories" }
    Returns: { building, current_time, current_day_name, courses: [{..., status}] }
    Status values: 'ongoing' | 'upcoming' | 'later_today' | 'past_today' | 'other_day'
    """
    data = request.get_json()
    if not data or 'building' not in data:
        return jsonify({"error": "Missing 'building' in request body"}), 400

    building_name = data['building'].strip()
    now = datetime.now()
    current_day = now.weekday()  # 0=Mon … 6=Sun
    current_time_str = now.strftime("%H:%M")

    day_abbrs = {0: 'Mon', 1: 'Tue', 2: 'Wed', 3: 'Thu', 4: 'Fri', 5: 'Sat', 6: 'Sun'}
    day_names = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday',
                 3: 'Thursday', 4: 'Friday', 5: 'Saturday', 6: 'Sunday'}
    today_abbr = day_abbrs[current_day]

    base = {"building": building_name,
            "current_time": current_time_str,
            "current_day_name": day_names[current_day]}

    if course_df.empty:
        return jsonify({**base, "courses": []}), 200

    # Match building — try exact, then partial keyword
    rows = course_df[course_df['building'].str.contains(building_name, case=False, na=False)]
    if rows.empty:
        for word in building_name.split():
            if len(word) > 4:
                rows = course_df[course_df['building'].str.contains(word, case=False, na=False)]
                if not rows.empty:
                    break

    if rows.empty:
        return jsonify({**base, "courses": []}), 200

    def _mins(t: str) -> int:
        try:
            h, m = str(t).split(':')
            return int(h) * 60 + int(m)
        except Exception:
            return -1

    cur_mins = _mins(current_time_str)

    def _status(row) -> str:
        days_str = str(row.get('days', '') or '')
        is_today = today_abbr in days_str
        s = _mins(str(row.get('start_time', '') or ''))
        e = _mins(str(row.get('end_time', '') or ''))
        if not is_today:
            return 'other_day'
        if s != -1 and e != -1 and s <= cur_mins <= e:
            return 'ongoing'
        if s != -1 and cur_mins < s <= cur_mins + 180:
            return 'upcoming'
        if s != -1 and s > cur_mins:
            return 'later_today'
        return 'past_today'

    keep = ['course_code', 'title', 'room', 'start_time', 'end_time', 'days']
    unique_rows = (rows[keep]
                   .drop_duplicates(subset=['course_code', 'room', 'start_time'])
                   .head(40))

    status_order = {'ongoing': 0, 'upcoming': 1, 'later_today': 2,
                    'past_today': 3, 'other_day': 4}

    courses = []
    for _, row in unique_rows.iterrows():
        st = _status(row)
        courses.append({
            'course_code': str(row['course_code']),
            'title':       str(row['title']),
            'room':        str(row.get('room', '') or ''),
            'start_time':  str(row.get('start_time', '') or ''),
            'end_time':    str(row.get('end_time', '') or ''),
            'days':        str(row.get('days', '') or ''),
            'status':      st,
        })

    courses.sort(key=lambda c: (status_order.get(c['status'], 5), c['start_time']))
    return jsonify({**base, "courses": courses}), 200


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "ok", "message": "NLP API is running"}), 200


if __name__ == '__main__':
    print("\nStarting NLP API server on http://localhost:5001")
    print("Endpoints:")
    print("  POST /parse  - Text navigation query")
    print("  POST /voice  - Voice transcription + intent")
    print("  GET  /health - Health check")
    app.run(debug=True, port=5001)
