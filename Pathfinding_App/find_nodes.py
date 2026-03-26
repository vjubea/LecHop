import json
import re
import math

def get_dist(lat1, lon1, lat2, lon2):
    R = 6371e3
    phi1 = lat1 * math.pi / 180
    phi2 = lat2 * math.pi / 180
    delta_phi = (lat2 - lat1) * math.pi / 180
    delta_lambda = (lon2 - lon1) * math.pi / 180
    a = math.sin(delta_phi / 2) * math.sin(delta_phi / 2) + \
        math.cos(phi1) * math.cos(phi2) * \
        math.sin(delta_lambda / 2) * math.sin(delta_lambda / 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def dist_to_segment(p, v, w):
    # p is point (lat, lng), v and w are segment endpoints
    # approximate using euclidean for short distances or just check if close to line
    # Simple approach: check if distance to v + distance to w is close to distance v-w
    d_vw = get_dist(v[0], v[1], w[0], w[1])
    d_pv = get_dist(p[0], p[1], v[0], v[1])
    d_pw = get_dist(p[0], p[1], w[0], w[1])
    return d_pv + d_pw - d_vw

# Coordinates
buildings = {
    "HP": (45.38205849, -75.69761664), # Herzberg
    "ML": (45.381923, -75.6997),       # Library
    "AP": (45.382865, -75.698992),     # Azrieli Pavilion
    "LA": (45.38089798, -75.69915622)  # Loeb A
}

# Read file
with open('/Users/anasabushaikha/Documents/project-group-7/Project/campus_map_app/graph_data.js', 'r') as f:
    content = f.read()

# Extract JSON
# Assuming content starts with "const graphData = {" and ends with "};" or similar
# We'll look for the first { and the last }
start = content.find('{')
end = content.rfind('}')
json_str = content[start:end+1]

try:
    data = json.loads(json_str)
except json.JSONDecodeError as e:
    print(f"Error parsing JSON: {e}")
    # Try to fix common JS object issues if strict JSON fails (e.g. trailing commas)
    # For now, let's assume it's valid JSON or close enough
    exit(1)

candidates = {
    "HP_ML": [],
    "HP_AP": [],
    "HP_LA": []
}

for nid, node in data.items():
    lat = node['lat']
    lng = node['lng']
    p = (lat, lng)
    
    # Check HP -> ML
    diff = dist_to_segment(p, buildings["HP"], buildings["ML"])
    if diff < 5: # within 5 meters of the "straight line" path (sum of distances)
        candidates["HP_ML"].append((nid, diff, get_dist(p[0], p[1], buildings["HP"][0], buildings["HP"][1])))

    # Check HP -> AP
    diff = dist_to_segment(p, buildings["HP"], buildings["AP"])
    if diff < 5:
        candidates["HP_AP"].append((nid, diff, get_dist(p[0], p[1], buildings["HP"][0], buildings["HP"][1])))

    # Check HP -> LA
    diff = dist_to_segment(p, buildings["HP"], buildings["LA"])
    if diff < 5:
        candidates["HP_LA"].append((nid, diff, get_dist(p[0], p[1], buildings["HP"][0], buildings["HP"][1])))

print("Candidates for HP -> ML:")
for c in sorted(candidates["HP_ML"], key=lambda x: x[1])[:5]:
    print(c)

print("\nCandidates for HP -> AP:")
for c in sorted(candidates["HP_AP"], key=lambda x: x[1])[:5]:
    print(c)

print("\nCandidates for HP -> LA:")
for c in sorted(candidates["HP_LA"], key=lambda x: x[1])[:5]:
    print(c)
