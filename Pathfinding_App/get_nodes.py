import requests
import os
from Node import Node
from Graph import Graph

CARLETON_BUILDINGS = [
    "Mackenzie Building, Carleton University",
    "Minto Case, Carleton University",
    "Canal Building, Carleton University",
    "Richcraft Hall, Carleton University",
    "University Centre, Carleton University",
    "MacOdrum Library, Carleton University",
    "Athletics, Carleton University",
    "Dunton Tower, Carleton University",
    "Paterson Hall, Carleton University",
    "Tory Building, Carleton University",
    "Azrieli Theatre, Carleton University",
    "Azrieli Pavilion, Carleton University",
    "Herzberg Laboratories, Carleton University",
    "Loeb Building, Carleton University",
    "Southam Hall, Carleton University",
    "Residence Commons, Carleton University",
    "Stormont House, Carleton University",
    "Dundas House, Carleton University",
    "Leeds House, Carleton University",
    "Prescott House, Carleton University",
    "Renfrew House, Carleton University",
    "Lanark House, Carleton University",
    "Grenville House, Carleton University",
    "Russell House, Carleton University",
    "Glengarry House, Carleton University",
    "Frontenac House, Carleton University",
    "Lennox and Addington House, Carleton University",
    "Nicol Building, Carleton University",
    "Health Sciences Building, Carleton University",
    "Teraanga Commons, Carleton University",
    "VSIM, Carleton University",
    "Nesbitt Biology Building, Carleton University",
    "Social Sciences Research Building, Carleton University"
]

def fetch_building_data(building_name, api_key):
    base_url = "https://maps.googleapis.com/maps/api/geocode/json"
    params = {
        "address": building_name,
        "key": api_key
    }
    
    try:
        response = requests.get(base_url, params=params)
        if response.status_code == 200:
            return response.text 
        else:
            print(f"Error fetching {building_name}: {response.status_code}")
            return None
    except Exception as e:
        print(f"Request failed for {building_name}: {e}")
        return None

def build_graph(api_key):
    graph = Graph()
    
    print(f"fetching data for {len(CARLETON_BUILDINGS)} buildings...")
    
    for name in CARLETON_BUILDINGS:
        short_name = name.split(",")[0]
        
        print(f"processing: {short_name}")
        json_response = fetch_building_data(name, api_key)
        
        if json_response:
            try:
                node = Node(short_name, json_response, "Building")
                graph.add_node(node)
                print(f"  -> added {short_name} at {node.location}")
            except Exception as e:
                print(f"  -> failed to create node for {short_name}: {e}")
        
    return graph

if __name__ == "__main__":
    API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY")
    
    if not API_KEY:
        print("Please enter your Google Maps API Key below.")
        API_KEY = input("API Key: ").strip()
    
    if API_KEY:
        carleton_graph = build_graph(API_KEY)
        carleton_graph.save_to_file("carleton_graph.pkl")
        print("\nSuccess! Map data saved to carleton_graph.pkl")
    else:
        print("No API Key provided. Exiting.")

