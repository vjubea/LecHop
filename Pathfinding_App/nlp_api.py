"""
Flask API for Natural Language Processing of campus navigation queries.
Exposes the NLP parsing functionality to the frontend.
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from datetime import datetime

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend access

BUILDING_CONCEPTS = {
    "LA": ["loeb building", "loeb a", "social sciences"],
    "AR": ["loeb building", "loeb"],
    "SA": ["southam hall", "kailash mital theatre"],
    "TB": ["tory building", "registrar office"],
    "TD": ["tory building"],
    "PA": ["paterson hall", "languages"],
    "ML": ["macodrum library", "library", "books", "study", "quiet zone", "lib"],
    "NN": ["nideyinàn", "unicentre", "university centre", "food court", "starbucks", "uc"],
    "AC": ["athletics", "athletics building"],
    "GY": ["gym", "workout", "fitness", "pool"],
    "MC": ["minto case", "engineering case"],
    "ME": ["mackenzie building", "engineering", "trains"],
    "AA": ["architecture building", "design"],
    "IH": ["ice house", "hockey"],
    "CB": ["canal building"],
    "HP": ["herzberg laboratories", "herzberg", "math building", "physics", "science"],
    "AT": ["azrieli theatre", "lecture hall"],
    "AP": ["azrieli pavilion"],
    "DT": ["dunton tower", "tower", "tallest building"],
    "RB": ["richcraft hall", "river building", "journalism"],
    "SC": ["steacie building", "chemistry"],
    "HS": ["health sciences", "health sciences building"],
    "NI": ["nicol building", "bridgehead","business school", "sprott"],
    "SP": ["st patricks building", "st pats", "art gallery"],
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

    # Residence Buildings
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

print("Loading AI Models... (This takes a few seconds)")
nlp = spacy.load("en_core_web_sm")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

print("Indexing Building Concepts...")
building_ids = []
building_vectors = []

for b_id, phrases in BUILDING_CONCEPTS.items():
    for phrase in phrases:
        building_ids.append(b_id)
        building_vectors.append(embedder.encode(phrase))

building_matrix = np.array(building_vectors)
print("NLP API Ready!")


def get_best_match(text_chunk):
    """Find the best matching building for a given text phrase using semantic similarity."""
    chunk_vec = embedder.encode(text_chunk).reshape(1, -1)
    scores = cosine_similarity(chunk_vec, building_matrix)[0]
    best_idx = np.argmax(scores)
    best_score = scores[best_idx]

    if best_score > 0.65:
        return building_ids[best_idx], best_score
    return None, 0


def parse_route(user_input):
    """Parse natural language input to extract start and end buildings for route finding."""
    doc = nlp(user_input)
    potential_hits = []
    processed_texts = set()

    # Build candidate list: noun chunks + meaningful individual tokens
    candidates = list(doc.noun_chunks)
    for token in doc:
        if not token.is_stop and not token.is_punct:
            candidates.append(token)

    # Extract and match building references
    for item in candidates:
        text = item.text.lower().strip()
        clean_text = text.replace("the ", "").replace("a ", "").replace("my ", "")

        # Skip common words that aren't buildings
        if clean_text in ["i", "me", "us", "you", "place", "location", "route", "way", "campus"]:
            continue

        # Skip duplicates
        if clean_text in processed_texts:
            continue

        processed_texts.add(clean_text)

        # Try to match against building database
        b_id, score = get_best_match(clean_text)

        if b_id:
            start_pos = item.start_char if hasattr(item, 'start_char') else item.idx
            potential_hits.append({
                "id": b_id,
                "text": clean_text,
                "score": score,
                "pos": start_pos
            })

    # Deduplicate: keep highest scoring match for each building
    unique_hits = []
    seen_ids = set()
    potential_hits.sort(key=lambda x: x['score'], reverse=True)

    for hit in potential_hits:
        if hit['id'] not in seen_ids:
            unique_hits.append(hit)
            seen_ids.add(hit['id'])

    # Sort by position in sentence for role detection
    unique_hits.sort(key=lambda x: x['pos'])

    if not unique_hits:
        return {"error": "No buildings identified in your query."}

    start_node = None
    end_node = None

    # Determine role (start/end) for each building based on context
    for hit in unique_hits:
        # Find token index for this building mention
        token_idx = 0
        for token in doc:
            if token.idx == hit['pos']:
                token_idx = token.i
                break

        role = "UNKNOWN"

        # Look backwards for directional words
        for i in range(1, 4):
            if token_idx - i < 0: break
            prev_word = doc[token_idx - i].text.lower()
            if prev_word in ["from", "start", "leaving", "at"]:
                role = "START"
                break
            if prev_word in ["to", "towards", "into", "head", "visit"]:
                role = "END"
                break

        # Look forwards for directional words (handles "nicol to gym")
        if role == "UNKNOWN":
            for i in range(1, 3):
                if token_idx + i >= len(doc): break
                next_word = doc[token_idx + i].text.lower()
                if next_word in ["to", "towards", "into"]:
                    role = "START"
                    break

        if role == "START": start_node = hit['id']
        if role == "END": end_node = hit['id']

    # Apply smart defaults when roles unclear
    if len(unique_hits) == 2:
        if not start_node and not end_node:
            # Assume first building is start, second is end
            start_node = unique_hits[0]['id']
            end_node = unique_hits[1]['id']
        elif start_node and not end_node:
            # Find the other building and make it end
            for h in unique_hits:
                if h['id'] != start_node: end_node = h['id']
        elif end_node and not start_node:
            # Find the other building and make it start
            for h in unique_hits:
                if h['id'] != end_node: start_node = h['id']

    # Final defaults
    if not start_node: start_node = "CURRENT_LOCATION"
    if not end_node and len(unique_hits) == 1: end_node = unique_hits[0]['id']

    return {
        "start": start_node,
        "end": end_node,
        "tunnel_mode": "tunnel" in user_input.lower()
    }


@app.route('/parse', methods=['POST'])
def parse_query():
    """
    API endpoint to parse natural language navigation queries.

    Expected JSON input:
    {
        "query": "from loeb to the gym"
    }

    Returns JSON:
    {
        "start": "LOEB",
        "end": "ATHLETICS",
        "tunnel_mode": false,
        "current_time": "14:30",
        "current_day": 1
    }
    or
    {
        "error": "No buildings identified in your query."
    }
    """
    data = request.get_json()

    if not data or 'query' not in data:
        return jsonify({"error": "Missing 'query' field in request"}), 400

    user_query = data['query']
    result = parse_route(user_query)

    # Add current time and day (assuming current time as per requirements)
    now = datetime.now()
    result['current_time'] = now.strftime("%H:%M")
    result['current_day'] = now.weekday()  # 0=Monday, 6=Sunday

    if 'error' in result:
        return jsonify(result), 400

    return jsonify(result), 200


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint to verify API is running."""
    return jsonify({"status": "ok", "message": "NLP API is running"}), 200


if __name__ == '__main__':
    print("\n🚀 Starting NLP API server on http://localhost:5001")
    print("📍 Endpoints:")
    print("  POST /parse - Parse natural language queries")
    print("  GET  /health - Health check")
    app.run(debug=True, port=5001)
