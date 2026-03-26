# Natural Language Processing Setup Guide

This guide explains how to run the Campus Map app with natural language route finding.

## Prerequisites

- Python 3.8+
- pip (Python package manager)
- Modern web browser

## Installation Steps

### 1. Install Python Dependencies

```bash
cd Project
pip install -r requirements.txt
```

### 2. Download spaCy Language Model

```bash
python -m spacy download en_core_web_sm
```

## Running the Application

You need to run **two servers simultaneously**:

### Terminal 1: Start the NLP API Server

```bash
cd Project
python nlp_api.py
```

You should see:
```
Loading AI Models... (This takes a few seconds)
Indexing Building Concepts...
NLP API Ready!

🚀 Starting NLP API server on http://localhost:5000
📍 Endpoints:
  POST /parse - Parse natural language queries
  GET  /health - Health check
```

### Terminal 2: Start the Frontend Server

```bash
cd Project/campus_map_app
python3 -m http.server 8000
```

You should see:
```
Serving HTTP on 0.0.0.0 port 8000 (http://0.0.0.0:8000/) ...
```

### 3. Open the Application

Navigate to: **http://localhost:8000**

## Using Natural Language Input

The app now has an "Ask Naturally" section where you can type phrases like:

### Example Queries

✅ **"from loeb to the gym"**
- Start: Loeb Building
- End: Athletics

✅ **"nicol to library through tunnels"**
- Start: Nicol Building
- End: MacOdrum Library
- Route: Tunnel mode enabled

✅ **"go to herzberg"**
- Start: Current Location (GPS)
- End: Herzberg Laboratories

✅ **"from dunton tower to the food court"**
- Start: Dunton Tower
- End: University Centre

✅ **"math building to gym"**
- Start: Herzberg Laboratories (recognized as "math building")
- End: Athletics (recognized as "gym")

### How It Works

1. Type your natural language query in the "Ask Naturally" box
2. Click "Find Route" (or press Enter)
3. The NLP API parses your query to identify:
   - Starting building
   - Destination building
   - Tunnel preference (if mentioned)
4. The system automatically:
   - Sets the current time as departure time
   - Populates the form fields
   - Triggers the pathfinding algorithm
5. View your 3 alternative routes on the map!

## Building Name Recognition

The NLP system recognizes various ways to refer to buildings:

| Building | Recognized Names |
|----------|-----------------|
| Loeb Building | "loeb", "social sciences", "la" |
| Library | "library", "macodrum", "books", "study", "ml" |
| Athletics | "gym", "athletics", "workout", "pool", "fitness", "ac" |
| Herzberg | "herzberg", "math building", "physics", "science", "hp" |
| Unicentre | "unicentre", "food court", "starbucks", "uc" |
| Dunton Tower | "dunton", "tower", "tallest building", "dt" |
| Nicol Building | "nicol", "business school", "sprott", "ni" |

...and many more!

## Troubleshooting

### NLP API not responding
- Make sure the Flask server is running on port 5000
- Check for CORS errors in browser console
- Verify Python dependencies are installed

### "No buildings identified" error
- Try using more common building names
- Check spelling
- Use phrases like "from X to Y" for clarity

### Frontend can't load
- Ensure you're running the HTTP server (not opening index.html directly)
- CORS requires the frontend to be served over HTTP

## Architecture

```
User Input
    ↓
Frontend (JavaScript)
    ↓ HTTP POST
NLP API Server (Flask on :5000)
    ↓ spaCy + SentenceTransformers
Parsed Buildings + Current Time
    ↓ JSON Response
Frontend Pathfinding (A* Algorithm)
    ↓
Map Visualization (Leaflet.js)
```

## API Endpoint Details

### POST /parse

**Request:**
```json
{
  "query": "from loeb to the gym"
}
```

**Response:**
```json
{
  "start": "LOEB",
  "end": "ATHLETICS",
  "tunnel_mode": false,
  "current_time": "14:30",
  "current_day": 1
}
```

### GET /health

**Response:**
```json
{
  "status": "ok",
  "message": "NLP API is running"
}
```

## Technical Stack

- **Frontend**: Leaflet.js, Vanilla JavaScript, Tailwind CSS
- **NLP Backend**: Flask, spaCy, SentenceTransformers
- **Pathfinding**: Modified Dijkstra (K-shortest paths)
- **ML**: Random Forest for traffic prediction
