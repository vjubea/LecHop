import os
import requests
from Graph import Graph

CANDIDATE_DISTANCE_METERS = 150  # max distance to even consider checking path

def get_walking_route(origin_node, dest_node, api_key):
    """
    queries google directions api for walking route.
    returns (distance, duration) or (None, None)
    """
    base_url = "https://maps.googleapis.com/maps/api/directions/json"
    
    origin = f"{origin_node.location[0]},{origin_node.location[1]}"
    dest = f"{dest_node.location[0]},{dest_node.location[1]}"
    
    params = {
        "origin": origin,
        "destination": dest,
        "mode": "walking",
        "key": api_key
    }
    
    try:
        response = requests.get(base_url, params=params)
        data = response.json()
        
        if data['status'] == 'OK' and len(data['routes']) > 0:
            leg = data['routes'][0]['legs'][0]
            dist_val = leg['distance']['value'] # meters
            duration_val = leg['duration']['value'] # seconds
            return dist_val, duration_val
            
    except Exception as e:
        print(f"api request failed: {e}")
        
    return None, None

def smart_connect(graph_file="carleton_graph.pkl", api_key=None):
    if not api_key:
        print("error: api key required")
        return

    print(f"loading graph from {graph_file}...")
    graph = Graph.load_from_file(graph_file)
    nodes = graph.get_all_nodes()
    
    print(f"processing {len(nodes)} nodes...")
    
    # clear existing neighbors
    for node in nodes:
        node.neighbors = {}
        
    edge_count = 0
    api_calls = 0
    
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            node_a = nodes[i]
            node_b = nodes[j]
            
            # 1. straight line filter
            straight_dist = node_a.get_distance(node_b)
            
            if straight_dist > CANDIDATE_DISTANCE_METERS:
                continue
                
            # 2. google directions check
            print(f"checking {node_a.name} <-> {node_b.name} (air: {straight_dist:.0f}m)...")
            
            walk_dist, walk_time = get_walking_route(node_a, node_b, api_key)
            api_calls += 1
            
            if walk_dist is not None:
                # valid neighbor if walkable path exists
                node_a.add_neighbor(node_b, weight=walk_dist)
                node_b.add_neighbor(node_a, weight=walk_dist)
                edge_count += 1
                print(f"  -> connected! walk: {walk_dist}m")
            else:
                print("  -> no walking route found")

    print(f"\nfinished! added {edge_count} verified edges")
    print(f"total api calls: {api_calls}")
    
    graph.save_to_file(graph_file)
    graph.save_to_json("carleton_graph.json")  # export json

if __name__ == "__main__":
    API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY")
    if not API_KEY:
        API_KEY = input("Enter Google Maps API Key: ").strip()
        
    smart_connect(api_key=API_KEY)
