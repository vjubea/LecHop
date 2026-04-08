import random
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from datetime import datetime, timedelta
import json
import csv
import os

# Configuration
CSV_FILE_PATH = 'carleton_courses_20251127_133308_with_size.csv'
OUTPUT_JSON_PATH = 'campus_map_app/traffic_data.json'

# Building Name Mapping (CSV Name -> App Name)
BUILDING_MAPPING = {
    "Minto Centre": "Minto Case",
    "Richcraft Hall": "River Building",
    "Health Science Building": "Health Sciences Building",
    "Nideyinàn  (former UC)": "Nideyinàn",
    "University Centre": "Nideyinàn",
    "St. Patrick's Building": "St. Patrick's Building",
    "Mackenzie Building": "Mackenzie Building",
    "Azrieli Theatre": "Azrieli Theatre",
    "Southam Hall": "Southam Hall",
    "Loeb Building": "Loeb Building",
    "Tory Building": "Tory Building",
    "Nicol Building": "Nicol Building",
    "Canal Building": "Canal Building",
    "Herzberg Laboratories": "Herzberg Laboratories",
    "Paterson Hall": "Paterson Hall",
    "Steacie Building": "Steacie Building",
}

def get_app_building_name(csv_name):
    """Maps CSV building name to App building name."""
    return BUILDING_MAPPING.get(csv_name, csv_name)

def parse_time(time_str):
    """Parses time string (HH:MM) into a datetime object."""
    if not time_str:
        return None
    try:
        return datetime.strptime(time_str, '%H:%M')
    except ValueError:
        return None

def get_day_indices(days_str):
    """Parses day string (e.g., 'Tue Thu') into a list of day indices (0=Mon, 4=Fri)."""
    if not days_str:
        return []
    
    day_map = {
        'Mon': 0, 'Tue': 1, 'Wed': 2, 'Thu': 3, 'Fri': 4, 'Sat': 5, 'Sun': 6
    }
    
    indices = []
    parts = days_str.split()
    for part in parts:
        if part in day_map:
            indices.append(day_map[part])
    return indices

# --- 1. Data Loading & Preparation ---

def load_training_data_from_csv(csv_path):
    """
    Parses the CSV and creates a DataFrame for training.
    Features: day_of_week, time_minutes, building_name
    Target: traffic_congestion
    """
    data = []
    print(f"Reading CSV from {csv_path}...")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # We need to track which building/day/times have NO classes to add "quiet" training examples
    # Otherwise the model might hallucinate traffic everywhere
    busy_slots = set() # (building, day, time_minutes)

    with open(csv_path, mode='r', encoding='utf-8-sig') as csvfile:
        reader = csv.DictReader(csvfile)
        
        for row in reader:
            building = row.get('building', '').strip()
            if not building or building == 'ON': continue
            
            app_building_name = get_app_building_name(building)
            
            start_time_str = row.get('start_time', '').strip()
            end_time_str = row.get('end_time', '').strip()
            days_str = row.get('days', '').strip()
            capacity_str = row.get('capacity', '0').strip()
            
            try:
                capacity = int(capacity_str) if capacity_str else 0
            except ValueError:
                capacity = 0

            if not start_time_str or not end_time_str or not days_str:
                continue

            start_dt = parse_time(start_time_str)
            end_dt = parse_time(end_time_str)
            day_indices = get_day_indices(days_str)

            if not start_dt or not end_dt:
                continue

            # Generate training points for this class
            # Congestion logic: High traffic 15 mins before start and 15 mins after end
            
            # Arrival Window
            arrival_start = start_dt - timedelta(minutes=15)
            arrival_end = start_dt + timedelta(minutes=5)
            
            # Departure Window
            departure_start = end_dt - timedelta(minutes=5)
            departure_end = end_dt + timedelta(minutes=15)
            
            intervals = []
            curr = arrival_start
            while curr <= arrival_end:
                intervals.append(curr)
                curr += timedelta(minutes=5)
                
            curr = departure_start
            while curr <= departure_end:
                intervals.append(curr)
                curr += timedelta(minutes=5)
            
            for dt in intervals:
                time_minutes = dt.hour * 60 + dt.minute
                
                for day_idx in day_indices:
                    # Add positive training example
                    data.append({
                        'day_of_week': day_idx,
                        'time_minutes': time_minutes,
                        'building_name': app_building_name,
                        'traffic_congestion': capacity
                    })
                    busy_slots.add((app_building_name, day_idx, time_minutes))

    # Add Negative Samples (Quiet times)
    # Randomly sample times that are NOT in busy_slots and assign 0 traffic
    # This teaches the model that "other times are quiet"
    print("Generating negative samples (quiet times)...")
    unique_buildings = list(set(d['building_name'] for d in data))
    
    for _ in range(len(data)): # Balance positive and negative samples roughly 1:1
        b = random.choice(unique_buildings)
        d = random.randint(0, 6)
        h = random.randint(7, 22) # 7 AM to 10 PM
        m = random.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55])
        t_min = h * 60 + m
        
        if (b, d, t_min) not in busy_slots:
            data.append({
                'day_of_week': d,
                'time_minutes': t_min,
                'building_name': b,
                'traffic_congestion': 0
            })

    return pd.DataFrame(data)

# --- 2. The ML Model Wrapper ---

class TrafficHeuristicModel:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42)
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        self.known_buildings = []

    def train(self, df):
        """
        Trains the ML model on the dataframe.
        """
        # Encode Building Names
        df['building_encoded'] = self.label_encoder.fit_transform(df['building_name'])
        self.known_buildings = list(self.label_encoder.classes_)
        
        X = df[['day_of_week', 'time_minutes', 'building_encoded']]
        y = df['traffic_congestion']
        
        print(f"Training Random Forest Regressor on {len(df)} samples...")
        self.model.fit(X, y)
        self.is_trained = True
        print("Training Complete.")

    def predict_batch(self, day, time_minutes, buildings):
        """
        Predicts traffic for a list of buildings at a specific time.
        """
        if not self.is_trained:
            raise Exception("Model not trained yet!")
            
        building_codes = self.label_encoder.transform(buildings)
        
        # Create feature matrix
        # Columns: day_of_week, time_minutes, building_encoded
        X = np.array([[day, time_minutes, code] for code in building_codes])
        
        predictions = self.model.predict(X)
        return dict(zip(buildings, predictions))

# --- 3. Main Execution ---

if __name__ == "__main__":
    # 1. Load Data
    df = load_training_data_from_csv(CSV_FILE_PATH)
    
    # 2. Train Model
    traffic_ai = TrafficHeuristicModel()
    traffic_ai.train(df)
    
    # 3. Generate Full JSON Data for App
    print("Generating full traffic schedule for app...")
    traffic_data = {}
    
    all_buildings = traffic_ai.known_buildings
    
    # Initialize structure
    for b in all_buildings:
        traffic_data[b] = {}
        for d in range(7):
            traffic_data[b][str(d)] = {}

    # Iterate through all 5-minute intervals in a day
    # 08:00 to 22:00 (to save space, or full 24h?)
    # App seems to handle any time. Let's do 08:00 to 22:00
    
    times_to_predict = []
    for h in range(8, 22):
        for m in range(0, 60, 5):
            times_to_predict.append(h * 60 + m)
            
    total_steps = 7 * len(times_to_predict)
    step_count = 0
    
    for day in range(7):
        for t_min in times_to_predict:
            # Batch predict for all buildings at this time step
            preds = traffic_ai.predict_batch(day, t_min, all_buildings)
            
            time_str = f"{t_min // 60:02d}:{t_min % 60:02d}"
            
            for b, traffic in preds.items():
                # Filter low noise predictions
                val = int(round(traffic))
                if val > 5: # Threshold to ignore "noise" from ML
                    traffic_data[b][str(day)][time_str] = val
            
            step_count += 1
            if step_count % 500 == 0:
                print(f"Progress: {step_count}/{total_steps} steps generated...")

    # 4. Save to JSON
    print(f"Writing JSON to {OUTPUT_JSON_PATH}...")
    with open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as jsonfile:
        json.dump(traffic_data, jsonfile, indent=2)
    
    print("Done! ML-generated traffic data saved.")