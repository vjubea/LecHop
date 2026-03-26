import csv
import json
import datetime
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
    # Add others as needed based on the CSV content
}

def get_app_building_name(csv_name):
    """Maps CSV building name to App building name."""
    return BUILDING_MAPPING.get(csv_name, csv_name)

def parse_time(time_str):
    """Parses time string (HH:MM) into a datetime object."""
    if not time_str:
        return None
    try:
        return datetime.datetime.strptime(time_str, '%H:%M')
    except ValueError:
        return None

def get_day_indices(days_str):
    """Parses day string (e.g., 'Tue Thu') into a list of day indices (0=Mon, 4=Fri)."""
    if not days_str:
        return []
    
    day_map = {
        'Mon': 0,
        'Tue': 1,
        'Wed': 2,
        'Thu': 3,
        'Fri': 4,
        'Sat': 5,
        'Sun': 6
    }
    
    indices = []
    parts = days_str.split()
    for part in parts:
        if part in day_map:
            indices.append(day_map[part])
    return indices

def generate_traffic_data():
    traffic_data = {}

    if not os.path.exists(CSV_FILE_PATH):
        print(f"Error: CSV file not found at {CSV_FILE_PATH}")
        return

    print(f"Reading CSV from {CSV_FILE_PATH}...")
    
    with open(CSV_FILE_PATH, mode='r', encoding='utf-8-sig') as csvfile:
        reader = csv.DictReader(csvfile)
        
        for row in reader:
            building = row.get('building', '').strip()
            if not building or building == 'ON': # Skip "ON LINE"
                continue
                
            app_building_name = get_app_building_name(building)
            
            # Initialize building data if not exists
            if app_building_name not in traffic_data:
                traffic_data[app_building_name] = {}
                for i in range(7): # 0-6 for Mon-Sun
                    traffic_data[app_building_name][str(i)] = {}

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

            # Model congestion: Traffic spikes around start and end times
            # Arrival: 15 mins before start to 5 mins after start
            # Departure: 5 mins before end to 15 mins after end
            
            intervals = []
            
            # Arrival Window
            arrival_start = start_dt - datetime.timedelta(minutes=15)
            arrival_end = start_dt + datetime.timedelta(minutes=5)
            curr = arrival_start
            while curr <= arrival_end:
                intervals.append(curr)
                curr += datetime.timedelta(minutes=5)
                
            # Departure Window
            departure_start = end_dt - datetime.timedelta(minutes=5)
            departure_end = end_dt + datetime.timedelta(minutes=15)
            curr = departure_start
            while curr <= departure_end:
                intervals.append(curr)
                curr += datetime.timedelta(minutes=5)
            
            for dt in intervals:
                time_key = dt.strftime('%H:%M')
                
                for day_idx in day_indices:
                    day_key = str(day_idx)
                    if time_key not in traffic_data[app_building_name][day_key]:
                        traffic_data[app_building_name][day_key][time_key] = 0
                    
                    traffic_data[app_building_name][day_key][time_key] += capacity

    # Fill in missing 0s for a complete timeline? 
    # The original JSON had 0s for all times. It might be safer to ensure we have entries.
    # But sparse might be okay if the app handles undefined as 0.
    # Looking at script.js: `const peopleCount = trafficData[bName][selectedDay][selectedHour] || 0;`
    # Wait, script.js uses `selectedHour` which seems to be just the hour integer in one place, 
    # but then later: `const timeKey = ${h}:${roundedM.toString().padStart(2, '0')};`
    # So it expects "HH:MM" keys.
    # And `|| 0` handles missing keys. So we don't strictly need to fill 0s.

    print(f"Writing JSON to {OUTPUT_JSON_PATH}...")
    
    with open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as jsonfile:
        json.dump(traffic_data, jsonfile, indent=2)
    
    print("Done!")

if __name__ == "__main__":
    generate_traffic_data()
