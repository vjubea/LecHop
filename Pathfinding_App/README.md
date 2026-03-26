# Carleton University Campus Map

Interactive campus navigation system with natural language processing, traffic-aware pathfinding, and multi-route visualization.

## Features

- **Natural Language Navigation**: Type queries like "from loeb to the gym" instead of selecting from dropdowns
- **Traffic-Aware Routing**: ML-based traffic prediction adjusts routes based on class schedules
- **Multi-Route Pathfinding**: See 3 alternative paths with distance, crowd estimates, and walking times
- **Tunnel & Outdoor Modes**: Choose between outdoor paths or underground tunnel routes
- **Time-Based Planning**: Set departure time to get accurate traffic predictions
- **Interactive Map**: Leaflet.js powered map with real-time route visualization
- **50+ Buildings**: Comprehensive campus coverage including academic buildings, residences, and parking

## Quick Start

### Prerequisites

- Python 3.8+
- Modern web browser

### Installation

1. **Install Python dependencies:**
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

2. **Start the NLP API server:**
```bash
python nlp_api.py
```
Should see: `🚀 Starting NLP API server on http://localhost:5001`

3. **Start the campus map (new terminal):**
```bash
cd campus_map_app
python3 run.py
```
The browser will automatically open to the map at http://localhost:8000

## Usage

### Natural Language Queries

Type phrases in the "Ask Naturally" box:

- **"from loeb to the gym"** → Loeb Building to Athletics
- **"nicol to library through tunnels"** → Tunnel route to MacOdrum Library
- **"go to herzberg"** → Current location to Herzberg Labs
- **"parking garage to food court"** → Parking Garage to Nideyinàn

### Manual Selection

Use the dropdown menus to select:
- Start location (or "Current Location" for GPS)
- Destination
- Route type (Outdoor/Tunnel)
- Departure time (day + time)

Click **Go** to see 3 alternative routes with metrics.

## Architecture

```
┌─────────────────────┐
│   User Interface    │
│  (HTML/CSS/JS)      │
└──────────┬──────────┘
           │
    ┌──────┴────────┐
    │               │
┌───▼────┐    ┌────▼─────┐
│ Manual │    │   NLP    │
│  Input │    │   Query  │
└───┬────┘    └────┬─────┘
    │              │
    │         ┌────▼─────────┐
    │         │  Flask API   │
    │         │  (Port 5001) │
    │         └────┬─────────┘
    │              │
    │         ┌────▼──────────────┐
    │         │ spaCy + Sentence  │
    │         │   Transformers    │
    │         └────┬──────────────┘
    │              │
    └──────┬───────┘
           │
    ┌──────▼──────────┐
    │  Building IDs   │
    │  (LA, AC, HP)   │
    └──────┬──────────┘
           │
    ┌──────▼───────────────┐
    │  buildings.js        │
    │  (Coordinates)       │
    └──────┬───────────────┘
           │
    ┌──────▼──────────────┐
    │ K-Shortest Paths    │
    │ (Modified Dijkstra) │
    └──────┬──────────────┘
           │
    ┌──────▼──────────────┐
    │  Traffic Data       │
    │  (ML Predictions)   │
    └──────┬──────────────┘
           │
    ┌──────▼──────────────┐
    │  Route Rendering    │
    │  (Leaflet.js)       │
    └─────────────────────┘
```

## Technical Stack

### Frontend
- **Leaflet.js** - Interactive mapping
- **Vanilla JavaScript** - No framework dependencies
- **Tailwind CSS** - Modern UI with glassmorphism design
- **CartoDB Voyager** - Premium map tiles

### Backend (NLP API)
- **Flask** - Lightweight web server
- **spaCy** - Natural language parsing
- **SentenceTransformers** - Semantic similarity (all-MiniLM-L6-v2)
- **scikit-learn** - Cosine similarity matching

### Pathfinding
- **Algorithm**: Modified Dijkstra with penalty-based K-shortest paths
- **Graph**: 250+ nodes across campus
- **Weights**: Haversine distance + traffic penalties

### ML Traffic Prediction
- **Model**: Random Forest Regressor
- **Features**: Day of week, time, building location
- **Training**: Synthetic data from class schedules
- **Output**: Congestion scores (0-100)

## Project Structure

```
Project/
├── README.md                    # This file
├── NLP_SETUP.md                # Detailed setup guide
├── requirements.txt            # Python dependencies
├── nlp_api.py                 # Flask NLP server
├── mlHeuristic.py             # Traffic prediction ML model
├── Node.py                    # Graph node data structure
├── Graph.py                   # Graph container & serialization
├── get_nodes.py               # Google Maps API integration
├── connect_graph.py           # Graph edge creation
└── campus_map_app/
    ├── run.py                 # Launch script (auto-opens browser)
    ├── index.html             # Main UI
    ├── script.js              # Pathfinding & NLP integration
    ├── buildings.js           # Building database (50+ buildings)
    ├── graph_data.js          # Graph nodes & edges
    └── traffic_data.json      # Traffic patterns by time/day
```

## Building Recognition

The NLP system recognizes various building names:

| Building Code | Names Recognized |
|--------------|------------------|
| LA | loeb, loeb building, social sciences |
| ML | library, macodrum, books, study |
| AC | athletics, athletics building |
| GY | gym, workout, fitness, pool |
| HP | herzberg, math building, physics, science |
| NN | nideyinàn, unicentre, food court, starbucks |
| DT | dunton tower, tower, tallest building |
| NI | nicol, business school, sprott |
| MC | minto case, engineering case |
| ME | mackenzie, engineering, trains |

...and 40+ more buildings including residences and parking lots.

## API Documentation

### POST /parse

Parse natural language navigation queries.

**Request:**
```json
{
  "query": "from loeb to the gym"
}
```

**Response:**
```json
{
  "start": "LA",
  "end": "GY",
  "tunnel_mode": false,
  "current_time": "14:30",
  "current_day": 1
}
```

**Error Response:**
```json
{
  "error": "No buildings identified in your query."
}
```

### GET /health

Check API status.

**Response:**
```json
{
  "status": "ok",
  "message": "NLP API is running"
}
```

## Data Flow

1. **User Input**: Natural language or manual selection
2. **NLP Processing** (if NL): Parse query → Extract buildings → Return frontend IDs
3. **Building Lookup**: Get coordinates from buildings.js
4. **Graph Search**: Find nearest graph nodes to start/end coordinates
5. **Pathfinding**: Run modified Dijkstra 3 times with edge penalties
6. **Traffic Weighting**: Apply time-based congestion scores to edges
7. **Route Calculation**: Compute distance, traffic, and estimated time
8. **Visualization**: Render 3 colored polylines on Leaflet map

## Traffic Prediction

The ML model predicts building traffic based on:
- **Class schedules**: High traffic 10 mins before/after classes
- **Time of day**: Peak hours 10am-2pm on weekdays
- **Building capacity**: Larger lecture halls = more traffic

Formula: `edge_weight = base_distance * (1.0 + traffic_score/200)`

## Pathfinding Algorithm

**K-Shortest Paths with Penalty Method:**

```
For k = 1 to 3:
  1. Run Dijkstra from start to end
  2. Record path and metrics
  3. Multiply all edges in path by 5x penalty
  4. Repeat to find alternative routes
```

This ensures route diversity while maintaining optimality.

## Development

### Adding Buildings

1. Add to `campus_map_app/buildings.js`:
```javascript
"XX": {
  "id": "XX",
  "lat": 45.xxxxx,
  "lng": -75.xxxxx,
  "name": "Building Name"
}
```

2. Add to `nlp_api.py` BUILDING_CONCEPTS:
```python
"XX": ["building name", "nickname", "alternative"],
```

3. Restart NLP API server

### Updating Graph Data

```bash
python get_nodes.py       # Fetch building coordinates
python connect_graph.py   # Generate graph edges
```

### Training Traffic Model

```bash
python mlHeuristic.py
```

## Troubleshooting

**NLP API not responding:**
- Ensure Flask server is running on port 5001
- Check for port conflicts (macOS AirPlay uses 5000)
- Verify dependencies installed: `pip list | grep -E "flask|spacy|sentence"`

**Frontend won't load:**
- Must use HTTP server, not file:// protocol
- Check browser console for CORS errors
- Verify both servers are running

**No buildings identified:**
- Try more common building names
- Use format "from X to Y" for clarity
- Check NLP API logs for parsing details

**Routes not calculating:**
- Verify start/end buildings exist in buildings.js
- Check graph_data.js is loaded correctly
- Ensure traffic_data.json is accessible

## Performance

- **NLP Response Time**: ~200-500ms (model loading + inference)
- **Pathfinding Speed**: <100ms for 3 routes on 250-node graph
- **Map Rendering**: <50ms for route visualization
- **Total Query Time**: ~1 second end-to-end

## Future Enhancements

- [ ] Real-time traffic data from campus sensors
- [ ] Accessibility routing (wheelchair-friendly paths)
- [ ] Indoor navigation with floor-level detail
- [ ] Mobile app with offline support
- [ ] Route sharing via URL parameters
- [ ] Save favorite locations
- [ ] Multi-language support
- [ ] Weather-based route suggestions

## Credits

**Developed for Carleton University**

- Graph pathfinding algorithms
- ML traffic prediction
- NLP semantic matching
- Interactive UI/UX design

## License

Educational project for Carleton University coursework.

## Support

For issues or questions, see `NLP_SETUP.md` for detailed troubleshooting.
