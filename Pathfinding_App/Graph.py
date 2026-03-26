import json
import pickle

class Graph:
    def __init__(self):
        self.nodes = {} 

    def add_node(self, node):
        self.nodes[node.name] = node

    def get_node(self, name):
        return self.nodes.get(name)

    def get_all_nodes(self):
        return list(self.nodes.values())

    def save_to_file(self, filename="carleton_graph.pkl"):
        try:
            with open(filename, 'wb') as f:
                pickle.dump(self, f)
            print(f"Graph saved to {filename}")
        except Exception as e:
            print(f"Error saving graph: {e}")

    def save_to_json(self, filename="carleton_graph.json"):
        try:
            nodes_list = [node.to_dict() for node in self.nodes.values()]
            with open(filename, 'w') as f:
                json.dump(nodes_list, f, indent=2)
            print(f"Graph exported to {filename}")
        except Exception as e:
            print(f"Error exporting to JSON: {e}")

    @staticmethod
    def load_from_file(filename="carleton_graph.pkl"):
        try:
            with open(filename, 'rb') as f:
                return pickle.load(f)
        except FileNotFoundError:
            print(f"File {filename} not found.")
            return None
        except Exception as e:
            print(f"Error loading graph: {e}")
            return None

    def __repr__(self):
        return f"Graph with {len(self.nodes)} nodes"

