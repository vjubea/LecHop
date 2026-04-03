"""
Flask API for Natural Language Processing of course-hopping queries.
Dynamically loads course data and maps natural language intents to physical campus buildings.
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd
import re
from datetime import datetime

app = Flask(__name__)
CORS(app)

print("Loading AI Models...")
nlp = spacy.load("en_core_web_sm")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# The Building Dictionary for Voice Intents
BUILDING_CONCEPTS = {
    "LA": ["loeb building", "loeb a", "social sciences", "loeb"],
    "SA": ["southam hall", "kailash mital theatre", "kailash mital theater", "southam"],
    "TB": ["tory building", "registrar office", "tory"],
    "PA": ["paterson hall", "languages", "paterson"],
    "ML": ["macodrum library", "library", "books", "study", "quiet zone", "lib"],
    "NN": ["nideyinàn", "unicentre", "university centre", "university center", "food court", "starbucks"],
    "MC": ["minto centre", "minto center", "minto case", "engineering case", "minto"],
    "ME": ["mackenzie building", "engineering", "trains", "mackenzie"],
    "AA": ["architecture building", "design", "architecture"],
    "HP": ["herzberg laboratories", "herzberg", "math building", "physics", "science"],
    "AT": ["azrieli theatre", "azrieli theater", "lecture hall"],
    "AP": ["azrieli pavilion"],
    "DT": ["dunton tower", "tower", "tallest building", "dunton"],
    "RB": ["richcraft hall", "river building", "journalism", "richcraft"],
    "SC": ["steacie building", "chemistry", "steacie"],
    "HS": ["health science", "health sciences building", "health"],
    "NI": ["nicol building", "business school", "sprott", "nicol"],
    "CB": ["canal building", "canal"], # NEW
    "SP": ["st patrick", "st patrick's building", "st patrick's"] # NEW
}

print("Loading Course Schedule Data...")
# Load the dynamic dataset from your web scraper
fall_csv_path = "course_data/fall2025/carleton_courses_clean_20260329_111105.csv"
winter_csv_path = "course_data/winter2026/carleton_courses_clean_20260329_110354.csv"
try:
    df1 = pd.read_csv(fall_csv_path)
    df2 = pd.read_csv(winter_csv_path)
    df = pd.concat([df1, df2], ignore_index=True)
    print(f"Loaded {len(df)} course sessions.")
except Exception as e:
    print(f"Error loading CSV: {e}")
    df = pd.DataFrame()

course_vectors = []
unique_courses = []
unique_df = df.drop_duplicates(subset=['course_code', 'title']).reset_index()

for index, row in unique_df.iterrows():
    description = row.get('description', '')
    concept_phrase = f"{row['title']} {description}".lower()
    
    unique_courses.append({"course_code": row['course_code'], "title": row['title']})
    course_vectors.append(embedder.encode(concept_phrase))

course_matrix = np.array(course_vectors)
print("NLP API Ready! Both Interaction Methods Supported.")


# --- HELPER FUNCTIONS ---

def check_for_building_intent(text):
    """Checks if the user is asking to scan a specific building, ignoring punctuation."""
    # Whisper adds grammar. Strip periods, commas, and question marks for safe matching.
    text_clean = re.sub(r'[.,?]', '', text.lower())
    
    for b_id, aliases in BUILDING_CONCEPTS.items():
        for alias in aliases:
            # The \b enforces "word boundaries" so 'uc' won't match inside 'introduction'
            pattern = r'\b' + re.escape(alias) + r'\b'
            
            if re.search(pattern, text_clean):
                return b_id
    return None

def check_for_course_code(text):
    """Detects standard Carleton course codes (e.g., 'COMP 3000', 'sysc3303')."""
    # Matches 4 letters, an optional space, and 4 digits
    match = re.search(r'\b([A-Za-z]{4})\s*(\d{4})\b', text)
    if match:
        # Standardize the format to exactly match the CSV (e.g., "COMP 3000")
        return f"{match.group(1).upper()} {match.group(2)}"
    return None

def get_courses_by_building_name(full_name):
    """Used by both Voice and CNN to lookup courses by a building's full name."""
    building_courses = df[df['building'].str.contains(full_name, case=False, na=False)]
    if building_courses.empty:
        return []
    return building_courses[['course_code', 'title', 'room', 'start_time', 'end_time']].to_dict('records')

def extract_topic(text):
    doc = nlp(text.lower())
    chunks = [chunk.text for chunk in doc.noun_chunks if not chunk.root.is_stop]
    return max(chunks, key=len) if chunks else text

def get_best_course_match(topic_keyword):
    if len(unique_courses) == 0:
        print("ERROR: Cannot match topic. The course database is empty.")
        return None, 0.0
    topic_vec = embedder.encode(topic_keyword).reshape(1, -1)
    scores = cosine_similarity(topic_vec, course_matrix)[0]
    best_idx = np.argmax(scores)
    best_score = float(scores[best_idx])
    
    if best_score > 0.35: 
        return unique_courses[best_idx], best_score
    return None, best_score


@app.route('/parse', methods=['POST'])
def parse_voice():
    """Handles both 'Scan Building via Voice' and 'Course Topic Search'."""
    data = request.get_json()
    if not data or 'query' not in data:
        return jsonify({"error": "Missing 'query'"}), 400
        
    user_query = data['query']
    
    # Method 1 Check: Did they say a building name?
    target_building_id = check_for_building_intent(user_query)
    if target_building_id:
        mapping = {
            "AT": "Azrieli Theatre", "TB": "Tory Building", "LA": "Loeb Building",
            "HP": "Herzberg Laboratories", "MC": "Minto Centre", "NN": "Nideyinàn",
            "ME": "Mackenzie Building", "DT": "Dunton Tower", "NI": "Nicol Building",
            "ML": "MacOdrum Library", "SA": "Southam Hall", "PA": "Paterson Hall",
            "RB": "Richcraft Hall", "SC": "Steacie Building", "HS": "Health Science Building",
            "CB": "Canal Building", "SP": "St. Patrick's Building"
        }
        full_name = mapping.get(target_building_id, "Unknown")
        courses_found = get_courses_by_building_name(full_name)
        
        return jsonify({
            "intent_type": "building_scan",
            "building_name": full_name,
            "courses_inside": courses_found
        }), 200
        
    # Method 2 Check: Did they explicitly say a course code?
    exact_course_code = check_for_course_code(user_query)
    
    if exact_course_code:
        course_data = df[df['course_code'] == exact_course_code]
        
        if not course_data.empty:
            title = course_data.iloc[0]['title']
            locations = course_data[['building', 'room', 'start_time']].to_dict('records')
            
            return jsonify({
                "intent_type": "course_hop",
                "extracted_topic": exact_course_code,
                "matched_course": {"course_code": exact_course_code, "title": title},
                "locations": locations,
                "confidence": 1.0 # 100% confidence because it's an exact regex match
            }), 200
            
    # Method 3 Check: If no building and no exact course code, find a semantic topic
    topic_keyword = extract_topic(user_query)
    matched_course, score = get_best_course_match(topic_keyword)
    
    if matched_course:
        locations = df[df['course_code'] == matched_course['course_code']][['building', 'room', 'start_time']].to_dict('records')
        return jsonify({
            "intent_type": "course_hop",
            "extracted_topic": topic_keyword,
            "matched_course": matched_course,
            "locations": locations,
            "confidence": score
        }), 200
        
    return jsonify({"error": "Could not understand the query or find a matching course."}), 404


if __name__ == '__main__':
    print("\n🚀 Starting Course Routing API on http://localhost:5001")
    app.run(debug=True, port=5001)