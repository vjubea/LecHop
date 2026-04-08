import json
import math

class Node:
    def __init__(self, name, response, type):
        '''
            name: name of the building
            location: location tuple(lattitude, longitude)
            type: type of node, defaults to building        
        '''
        parsed_response = json.loads(response)
        self.name = name
        try:
            location_dict = parsed_response['results'][0]['geometry']['location']
        except (KeyError, IndexError):
            raise ValueError(f"Could not parse location from API response for {name}")
        self.location = (location_dict['lat'], location_dict['lng'])
        self.type = type
        self.neighbors = {} 
    
    #string representation
    def __repr__(self):
        return f"name: {self.name}; type: {self.type}; location: {self.location}"
    
    def add_neighbor(self, neighbor, weight=None):
        if not isinstance(neighbor, Node):
            raise TypeError("Neighbor must be a Node object.")
        if neighbor == self:
            return 
        if weight is None:
            weight = self.get_distance(neighbor)
            
        self.neighbors[neighbor] = weight
    
    def get_distance(self, other_node):
        """
        calculates manhattan distance from one node to another
        """
        lat1, lon1 = self.location
        lat2, lon2 = other_node.location
        
        lat_diff = abs(lat1 - lat2) * 111000
        lon_diff = abs(lon1 - lon2) * 78000
        
        return lat_diff + lon_diff
    
    def to_dict(self):
        return {
            "type": self.type,
            "name": self.name,
            "coordinates": {
                "lat": self.location[0],
                "lng": self.location[1]
            },
            "neighbors": {neighbor.name: weight for neighbor, weight in self.neighbors.items()}
        }
