#!/usr/bin/env python3
"""
Campus Map Application Launcher
Simple script to start the server and open the map
"""

import http.server
import socketserver
import webbrowser
import os
from threading import Timer

PORT = 8000
URL = f"http://localhost:{PORT}"

def open_browser():
    """Open the browser after a short delay"""
    webbrowser.open(URL)

# Change to script directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

print("=" * 50)
print("  🗺️  Carleton Campus Map Application")
print("=" * 50)
print(f"\n✅ Server starting on port {PORT}...")
print(f"\n📍 Opening browser to: {URL}")
print(f"\nIf browser doesn't open, click here: {URL}")
print("\n" + "=" * 50)
print("Press Ctrl+C to stop the server")
print("=" * 50 + "\n")

# Open browser after 1 second
Timer(1.0, open_browser).start()

# Start server
Handler = http.server.SimpleHTTPRequestHandler
with socketserver.TCPServer(("", PORT), Handler) as httpd:
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n\n🛑 Server stopped. Goodbye!")
