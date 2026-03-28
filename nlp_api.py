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
from datetime import datetime

app = Flask(__name__)
CORS(app)

print("Loading AI Models... (This takes a few seconds)")
nlp = spacy.load("en_core_web_sm")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

print("Loading Course Schedule Data...")
# Load the dynamic dataset from your web scraper
csv_path = "course_data/carleton_courses_clean_20260225_114445.csv"
try:
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} course sessions.")
except Exception as e:
    print(f"Error loading CSV: {e}")
    df = pd.DataFrame()

# We need unique courses to build our embedding matrix
course_vectors = []
unique_courses = []

if not df.empty:
    # Drop duplicates so we only embed each course title once
    unique_df = df.drop_duplicates(subset=['course_code', 'title']).reset_index()
    
    print("Indexing Course Concepts...")
    for index, row in unique_df.iterrows():
        # We embed the title and the course code together so either can be matched
        concept_phrase = f"{row['course_code']} {row['title']}".lower()
        unique_courses.append({
            "course_code": row['course_code'],
            "title": row['title']
        })
        course_vectors.append(embedder.encode(concept_phrase))
    
    course_matrix = np.array(course_vectors)
    print("NLP API Ready! Indexed", len(unique_courses), "unique courses.")
else:
    print("WARNING: Starting without course data.")


def extract_core_topic(user_input):
    """Use Spacy to extract the core subject matter from the raw transcribed text."""
    doc = nlp(user_input.lower())
    
    # Try to find a meaningful noun chunk first (e.g., 'data science', 'computer science')
    chunks = [chunk.text for chunk in doc.noun_chunks 
              if not chunk.root.is_stop and chunk.text not in ["i", "me", "course", "class", "something", "learning"]]
    
    if chunks:
        # Return the longest/most descriptive noun chunk
        return max(chunks, key=len)
    
    # Fallback to the most meaningful single word if no chunks found
    for token in doc:
        if not token.is_stop and not token.is_punct and token.pos_ in ["NOUN", "PROPN"]:
            return token.text
            
    return user_input # Absolute fallback


def get_best_course_match(topic_keyword):
    """Find the best matching course for the extracted topic using semantic similarity."""
    if len(unique_courses) == 0:
        return None, 0
        
    topic_vec = embedder.encode(topic_keyword).reshape(1, -1)
    scores = cosine_similarity(topic_vec, course_matrix)[0]
    
    best_idx = np.argmax(scores)
    best_score = float(scores[best_idx]) # Convert from numpy float for JSON serialization
    
    # Threshold for matching: if the score is too low, we didn't find a good match
    if best_score > 0.35: 
        return unique_courses[best_idx], best_score
        
    return None, best_score


def lookup_course_location(course_code):
    """Look up all active or upcoming instances of a course in the schedule DataFrame."""
    # Filter the dataframe for the requested course
    course_instances = df[df['course_code'] == course_code]
    
    if course_instances.empty:
        return []
        
    locations = []
    for _, row in course_instances.iterrows():
        locations.append({
            "type": row.get('schedule', 'Class'),
            "building": row.get('building', 'Unknown'),
            "room": row.get('room', 'Unknown'),
            "start_time": row.get('start_time', 'Unknown'),
            "days": row.get('days', 'Unknown')
        })
        
    return locations


@app.route('/parse', methods=['POST'])
def parse_query():
    data = request.get_json()

    if not data or 'query' not in data:
        return jsonify({"error": "Missing 'query' field in request"}), 400

    user_query = data['query']
    
    # 1. Extract the intent
    topic_keyword = extract_core_topic(user_query)
    
    # 2. Match intent to a course
    matched_course, confidence_score = get_best_course_match(topic_keyword)
    
    if not matched_course:
        return jsonify({
            "error": "No matching courses found for your interest.",
            "extracted_intent": topic_keyword,
            "confidence": confidence_score
        }), 404
        
    # 3. Resolve the physical location
    locations = lookup_course_location(matched_course['course_code'])

    response = {
        "intent_extracted": topic_keyword,
        "matched_course": matched_course,
        "locations": locations,
        "confidence": confidence_score
    }
    
    return jsonify(response), 200


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "ok", "message": "Course Routing API is running"}), 200

if __name__ == '__main__':
    print("\n🚀 Starting Course Routing API on http://localhost:5001")
    app.run(debug=True, port=5001)