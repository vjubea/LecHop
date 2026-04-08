document.addEventListener('DOMContentLoaded', () => {
    // Initialize map
    const map = L.map('map', {
        zoomControl: false // We will add it manually to position it better
    }).setView([45.385, -75.695], 16);

    // Add Zoom Control to bottom right
    L.control.zoom({
        position: 'bottomright'
    }).addTo(map);

    // CartoDB Voyager Tiles (Premium Look)
    L.tileLayer('https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png', {
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
        subdomains: 'abcd',
        maxZoom: 20
    }).addTo(map);

    // Use the extracted building data
    // window.buildingData is loaded from buildings.js
    const buildings = Object.values(window.buildingData || {});
    // const markers = {}; // We don't need to store all markers anymore
    let currentPathLine = null;
    let activeMarkers = []; // Track active start/end markers
    let stairMarkers = []; // Track stair markers

    // Accessibility Data
    const stairsNodes = ['B35a', 'B37', 'B48']; // Nodes with stairs

    // Populate building list and markers
    const buildingList = document.getElementById('building-list');
    const fromSelect = document.getElementById('from-select');
    const toSelect = document.getElementById('to-select');

    // Add "Current Location" option to From select
    const optionCurrent = document.createElement('option');
    optionCurrent.value = "current";
    optionCurrent.textContent = "Current Location";
    optionCurrent.style.fontWeight = "bold";
    fromSelect.appendChild(optionCurrent);

    // Sort buildings by name for the list
    buildings.sort((a, b) => a.name.localeCompare(b.name));

    buildings.forEach(building => {
        // REMOVED: Default marker creation
        // const marker = L.marker([building.lat, building.lng]).addTo(map);
        // marker.bindPopup(`<b>${building.name}</b><br>Code: ${building.id}`);
        // markers[building.id] = marker;

        // Add to sidebar list
        const item = document.createElement('div');
        item.className = 'building-item';
        item.textContent = building.name;
        item.onclick = () => {
            map.setView([building.lat, building.lng], 18);
            // marker.openPopup(); // No marker to open anymore
        };
        buildingList.appendChild(item);

        // Add to dropdowns
        const optionFrom = document.createElement('option');
        optionFrom.value = building.id;
        optionFrom.textContent = building.name;
        fromSelect.appendChild(optionFrom);

        const optionTo = document.createElement('option');
        optionTo.value = building.id;
        optionTo.textContent = building.name;
        toSelect.appendChild(optionTo);
    });

    // Search functionality
    const searchInput = document.getElementById('search-input');
    if (searchInput) {
        searchInput.addEventListener('input', (e) => {
            const term = e.target.value.toLowerCase();
            const items = buildingList.getElementsByClassName('building-item');

            Array.from(items).forEach(item => {
                const name = item.textContent.toLowerCase();
                if (name.includes(term)) {
                    item.style.display = 'block';
                } else {
                    item.style.display = 'none';
                }
            });
        });
    }

    // Load traffic data
    let trafficData = {};
    fetch('traffic_data.json')
        .then(response => response.json())
        .then(data => {
            trafficData = data;
            console.log('Traffic data loaded');
        })
        .catch(err => console.error('Error loading traffic data:', err));

    // Pathfinding functionality
    const getDirectionsBtn = document.getElementById('get-directions-btn');
    const clearDirectionsBtn = document.getElementById('clear-directions-btn');
    const accessibilityToggle = document.getElementById('accessibility-toggle');

    // Toggle stair markers
    if (accessibilityToggle) {
        accessibilityToggle.addEventListener('change', () => {
            if (accessibilityToggle.checked) {
                // Show stair markers
                stairsNodes.forEach(nodeId => {
                    if (window.graphData[nodeId]) {
                        const node = window.graphData[nodeId];
                        const icon = L.divIcon({
                            html: '<i class="fa-solid fa-stairs text-brand-red text-xl"></i>',
                            className: 'bg-transparent',
                            iconSize: [20, 20],
                            iconAnchor: [10, 10]
                        });
                        const marker = L.marker([node.lat, node.lng], { icon: icon }).addTo(map);
                        marker.bindTooltip("Stairs (Avoided)", { direction: 'top' });
                        stairMarkers.push(marker);
                    }
                });
            } else {
                // Remove stair markers
                stairMarkers.forEach(m => map.removeLayer(m));
                stairMarkers = [];
            }
        });
    }

    if (getDirectionsBtn) {
        getDirectionsBtn.addEventListener('click', () => {
            const fromId = fromSelect.value;
            const toId = toSelect.value;
            const pathTypeInput = document.querySelector('input[name="path-type"]:checked');
            const pathType = pathTypeInput ? pathTypeInput.value : 'outdoor';

            const daySelect = document.getElementById('day-select');
            const timeInput = document.getElementById('time-input');
            const selectedDay = parseInt(daySelect.value);

            // Parse time input (e.g. "10:00", "14:30", "2pm")
            let selectedHour = 12; // Default
            const timeStr = timeInput.value.toLowerCase().trim();

            if (timeStr) {
                const match = timeStr.match(/(\d+)(?::(\d+))?\s*(am|pm)?/);
                if (match) {
                    let h = parseInt(match[1]);
                    const ampm = match[3];

                    if (ampm === 'pm' && h < 12) h += 12;
                    if (ampm === 'am' && h === 12) h = 0;

                    selectedHour = h;
                }
            }

            if (!fromId || !toId) {
                alert('Please select both a starting point and a destination.');
                return;
            }

            if (fromId === toId) {
                alert('Start and destination are the same.');
                return;
            }

            // Clear previous layers and markers
            if (window.pathLayers) {
                window.pathLayers.forEach(layer => map.removeLayer(layer));
            }
            window.pathLayers = [];

            activeMarkers.forEach(m => map.removeLayer(m));
            activeMarkers = [];

            if (window.backgroundGraphLayer) {
                map.removeLayer(window.backgroundGraphLayer);
                window.backgroundGraphLayer = null;
            }

            // Define the core pathfinding logic as a function we can call
            const executePathfinding = (startLat, startLng, endLat, endLng, startName, endName) => {
                const start = { lat: startLat, lng: startLng };
                const end = { lat: endLat, lng: endLng };

                // Add markers for Start and End
                const startMarker = L.marker([startLat, startLng]).addTo(map);
                startMarker.bindPopup(`<b>Start:</b> ${startName}`).openPopup();
                activeMarkers.push(startMarker);

                const endMarker = L.marker([endLat, endLng]).addTo(map);
                endMarker.bindPopup(`<b>End:</b> ${endName}`);
                activeMarkers.push(endMarker);

                // Find nearest nodes to start and end buildings
                const findNearestNode = (lat, lng, type) => {
                    let nearest = null;
                    let minDist = Infinity;
                    const nodes = window.graphData;

                    for (const id in nodes) {
                        const node = nodes[id];
                        let isTunnelNode = id.startsWith('T');
                        if (pathType === 'tunnel' && !isTunnelNode) continue;
                        if (pathType === 'outdoor' && isTunnelNode) continue;

                        const d = Math.sqrt(Math.pow(node.lat - lat, 2) + Math.pow(node.lng - lng, 2));
                        if (d < minDist) {
                            minDist = d;
                            nearest = node;
                        }
                    }
                    return nearest;
                };

                const startNode = findNearestNode(start.lat, start.lng, pathType);
                const endNode = findNearestNode(end.lat, end.lng, pathType);

                if (!startNode || !endNode) {
                    alert('Could not find path nodes near selected locations.');
                    return;
                }

                // Haversine formula to calculate distance in meters
                const calculateDistance = (lat1, lon1, lat2, lon2) => {
                    const R = 6371e3; // Earth radius in meters
                    const phi1 = lat1 * Math.PI / 180;
                    const phi2 = lat2 * Math.PI / 180;
                    const deltaPhi = (lat2 - lat1) * Math.PI / 180;
                    const deltaLambda = (lon2 - lon1) * Math.PI / 180;

                    const a = Math.sin(deltaPhi / 2) * Math.sin(deltaPhi / 2) +
                        Math.cos(phi1) * Math.cos(phi2) *
                        Math.sin(deltaLambda / 2) * Math.sin(deltaLambda / 2);
                    const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));

                    return R * c;
                };

                // Helper to get traffic penalty for a node
                const getTrafficPenalty = (nodeId) => {
                    // Find if this node belongs to a building
                    // We can check if the node ID matches a building ID or is close to one
                    // For simplicity, let's check if the node ID is a building ID in our traffic data
                    // Or if the node is a "door" to a building.

                    // Since our graph nodes might not map 1:1 to building names in traffic data,
                    // we can try to match by name if possible, or just use the building list.

                    // Better approach: Iterate through buildings, find the one closest to this node.
                    // If close enough (e.g. < 50m), apply that building's traffic score.

                    let maxPenalty = 1.0;

                    for (const b of buildings) {
                        const d = Math.sqrt(Math.pow(b.lat - window.graphData[nodeId].lat, 2) + Math.pow(b.lng - window.graphData[nodeId].lng, 2));
                        // 0.0005 degrees is roughly 50 meters
                        if (d < 0.0005) {
                            const bName = b.name;
                            if (trafficData[bName] && trafficData[bName][selectedDay]) {
                                const peopleCount = trafficData[bName][selectedDay][selectedHour] || 0;
                                // Map people count to penalty.
                                // E.g., 0 people -> 1.0 (no penalty)
                                // 100 people -> 1.5
                                // 500 people -> 3.5
                                const penalty = 1.0 + (peopleCount / 200.0);
                                if (penalty > maxPenalty) maxPenalty = penalty;
                            }
                        }
                    }
                    return maxPenalty;
                };

                // K-Shortest Paths using Penalty Method
                const findKShortestPaths = (startId, endId, k = 3) => {
                    const nodes = window.graphData;
                    const paths = [];

                    // Helper: A* Algorithm
                    const astar = () => {
                        const gScore = {}; // Cost from start to node
                        const fScore = {}; // Estimated total cost (g + h)
                        const previous = {};
                        const queue = []; // Priority queue

                        // Heuristic: Euclidean distance between node and end node
                        const heuristic = (nodeId) => {
                            const node = nodes[nodeId];
                            const endNode = nodes[endId];
                            return Math.sqrt(Math.pow(node.lat - endNode.lat, 2) + Math.pow(node.lng - endNode.lng, 2));
                        };

                        for (const id in nodes) {
                            gScore[id] = Infinity;
                            fScore[id] = Infinity;
                            previous[id] = null;
                        }

                        gScore[startId] = 0;
                        fScore[startId] = heuristic(startId);
                        queue.push(startId);

                        while (queue.length > 0) {
                            // Sort by fScore (lowest first)
                            queue.sort((a, b) => fScore[a] - fScore[b]);
                            const u = queue.shift();

                            if (u === endId) {
                                const path = [];
                                let curr = u;
                                while (curr) {
                                    path.unshift(curr);
                                    curr = previous[curr];
                                }
                                return path;
                            }

                            if (gScore[u] === Infinity) break;

                            const neighbors = nodes[u].surr || [];
                            for (const v of neighbors) {
                                if (!nodes[v]) continue;

                                let weight = Math.sqrt(Math.pow(nodes[u].lat - nodes[v].lat, 2) + Math.pow(nodes[u].lng - nodes[v].lng, 2));

                                // Apply Traffic Penalty to the destination node 'v'
                                const trafficPenalty = getTrafficPenalty(v);
                                weight *= trafficPenalty;

                                // Accessibility Penalty (Stairs)
                                if (accessibilityToggle && accessibilityToggle.checked && stairsNodes.includes(v)) {
                                    weight *= 1000; // Huge penalty to avoid stairs
                                }

                                // Check for penalty from previous paths
                                const edgeKey = [u, v].sort().join('-');
                                if (window.edgePenalties && window.edgePenalties[edgeKey]) {
                                    weight *= window.edgePenalties[edgeKey];
                                }

                                const tentativeGScore = gScore[u] + weight;
                                if (tentativeGScore < gScore[v]) {
                                    previous[v] = u;
                                    gScore[v] = tentativeGScore;
                                    fScore[v] = gScore[v] + heuristic(v);

                                    if (!queue.includes(v)) {
                                        queue.push(v);
                                    }
                                }
                            }
                        }
                        return null;
                    };

                    window.edgePenalties = {};

                    for (let i = 0; i < k; i++) {
                        const pathIds = astar();
                        if (!pathIds) break;

                        // Reconstruct coordinates and calculate total distance & traffic
                        const pathCoords = [];
                        let totalDistance = 0;
                        let totalPeople = 0;
                        const encounteredBuildings = new Set();

                        for (let j = 0; j < pathIds.length; j++) {
                            const id = pathIds[j];
                            const node = nodes[id];
                            pathCoords.push([node.lat, node.lng]);

                            // Calculate Distance
                            if (j > 0) {
                                const prevId = pathIds[j - 1];
                                totalDistance += calculateDistance(nodes[prevId].lat, nodes[prevId].lng, nodes[id].lat, nodes[id].lng);
                            }

                            // Calculate Traffic (Unique Buildings)
                            for (const b of buildings) {
                                const d = Math.sqrt(Math.pow(b.lat - node.lat, 2) + Math.pow(b.lng - node.lng, 2));
                                if (d < 0.0005) { // Close to building
                                    if (!encounteredBuildings.has(b.name)) {
                                        encounteredBuildings.add(b.name);
                                        if (trafficData[b.name] && trafficData[b.name][selectedDay]) {
                                            // Construct time key (e.g. "9:55")
                                            // selectedHour is just the hour. We need the minute from the input.
                                            // Re-parse input here or pass it down? 
                                            // Let's use the global timeInput value

                                            const timeInputVal = document.getElementById('time-input').value.toLowerCase().trim();
                                            let h = 12;
                                            let m = 0;

                                            const match = timeInputVal.match(/(\d+)(?::(\d+))?\s*(am|pm)?/);
                                            if (match) {
                                                h = parseInt(match[1]);
                                                m = match[2] ? parseInt(match[2]) : 0;
                                                const ampm = match[3];
                                                if (ampm === 'pm' && h < 12) h += 12;
                                                if (ampm === 'am' && h === 12) h = 0;
                                            }

                                            // Round to nearest 5 minutes
                                            let roundedM = Math.round(m / 5) * 5;
                                            if (roundedM === 60) {
                                                roundedM = 0;
                                                h += 1;
                                            }

                                            const timeKey = `${h}:${roundedM.toString().padStart(2, '0')}`;

                                            totalPeople += (trafficData[b.name][selectedDay][timeKey] || 0);
                                        }
                                    }
                                    break; // Found the building for this node
                                }
                            }
                        }

                        // Add start-to-first-node and last-node-to-end distances
                        totalDistance += calculateDistance(start.lat, start.lng, nodes[pathIds[0]].lat, nodes[pathIds[0]].lng);
                        totalDistance += calculateDistance(end.lat, end.lng, nodes[pathIds[pathIds.length - 1]].lat, nodes[pathIds[pathIds.length - 1]].lng);

                        paths.push({ coords: pathCoords, distance: totalDistance, people: Math.round(totalPeople) });

                        // Penalize edges in this path to find alternatives
                        for (let j = 0; j < pathIds.length - 1; j++) {
                            const u = pathIds[j];
                            const v = pathIds[j + 1];
                            const edgeKey = [u, v].sort().join('-');
                            window.edgePenalties[edgeKey] = (window.edgePenalties[edgeKey] || 1) * 5; // Increase weight by 5x
                        }
                    }

                    // Cleanup
                    delete window.edgePenalties;
                    return paths;
                };

                const foundPaths = findKShortestPaths(startNode.id, endNode.id, 3);

                if (foundPaths.length === 0) {
                    alert('No path found between these locations.');
                    return;
                }

                const colors = ['#FF0000', '#0000FF', '#800080']; // Red, Blue, Purple

                foundPaths.forEach((pathData, index) => {
                    // Add start and end building locations
                    const fullPath = [[start.lat, start.lng], ...pathData.coords, [end.lat, end.lng]];

                    const color = colors[index % colors.length];
                    const dashArray = pathType === 'tunnel' ? '5, 10' : null;

                    const polyline = L.polyline(fullPath, {
                        color: color,
                        weight: 5,
                        opacity: 0.8,
                        dashArray: dashArray
                    }).addTo(map);

                    // Add a tooltip with distance, traffic, and time
                    const distStr = Math.round(pathData.distance) + 'm';
                    const peopleStr = pathData.people + ' students';

                    // Calculate time: Base time + Traffic Delay
                    // Base speed: 1.4 m/s (~84 m/min)
                    // Traffic delay: Assume each 100 students adds 10% to travel time
                    const baseTimeMin = pathData.distance / 1.4 / 60;
                    const trafficFactor = 1 + (pathData.people / 1000);
                    const totalTimeMin = Math.round(baseTimeMin * trafficFactor);

                    const timeStr = totalTimeMin < 1 ? '< 1 min' : `~${totalTimeMin} min`;

                    polyline.bindTooltip(`Route ${index + 1}: ${distStr}, ${peopleStr}, ${timeStr}`, { sticky: true });

                    window.pathLayers.push(polyline);
                });

                // Fit bounds to show all paths
                if (window.pathLayers.length > 0) {
                    const group = new L.featureGroup(window.pathLayers);
                    map.fitBounds(group.getBounds(), { padding: [50, 50] });
                }
            };

            // Handle "Current Location" or standard building selection
            if (fromId === 'current') {
                if (!navigator.geolocation) {
                    alert('Geolocation is not supported by your browser.');
                    return;
                }

                getDirectionsBtn.textContent = "Locating...";
                getDirectionsBtn.disabled = true;

                navigator.geolocation.getCurrentPosition(
                    (position) => {
                        getDirectionsBtn.textContent = "Go";
                        getDirectionsBtn.disabled = false;
                        const startLat = position.coords.latitude;
                        const startLng = position.coords.longitude;

                        const endBuilding = window.buildingData[toId];
                        executePathfinding(startLat, startLng, endBuilding.lat, endBuilding.lng, "Current Location", endBuilding.name);
                    },
                    (error) => {
                        getDirectionsBtn.textContent = "Go";
                        getDirectionsBtn.disabled = false;
                        alert('Unable to retrieve your location. Please ensure you have granted location access.');
                        console.error(error);
                    }
                );
            } else {
                const startBuilding = window.buildingData[fromId];
                const endBuilding = window.buildingData[toId];
                executePathfinding(startBuilding.lat, startBuilding.lng, endBuilding.lat, endBuilding.lng, startBuilding.name, endBuilding.name);
            }
        });
    }

    if (clearDirectionsBtn) {
        clearDirectionsBtn.addEventListener('click', () => {
            if (window.pathLayers) {
                window.pathLayers.forEach(layer => map.removeLayer(layer));
                window.pathLayers = [];
            }
            // Remove active markers
            activeMarkers.forEach(m => map.removeLayer(m));
            activeMarkers = [];

            fromSelect.value = "";
            toSelect.value = "";
            map.setView([45.385, -75.695], 16);
            map.closePopup();
        });
    }

    // Natural Language Processing Integration
    const nlInput = document.getElementById('nl-input');
    const nlSubmitBtn = document.getElementById('nl-submit-btn');
    const nlStatus = document.getElementById('nl-status');

    if (nlSubmitBtn && nlInput) {
        nlSubmitBtn.addEventListener('click', async () => {
            const query = nlInput.value.trim();

            if (!query) {
                showNLStatus('Please enter a query', 'error');
                return;
            }

            // Show loading state
            nlSubmitBtn.disabled = true;
            nlSubmitBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Processing...';
            showNLStatus('Parsing your request...', 'info');

            try {
                // Call NLP API
                const response = await fetch('/api/parse', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({ query })
                });

                const data = await response.json();

                if (!response.ok || data.error) {
                    throw new Error(data.error || 'Failed to parse query');
                }

                let startId = data.start === "CURRENT_LOCATION" ? "current" : data.start;
                let endId = data.end;

                if (endId && !window.buildingData[endId]) {
                    throw new Error(`Building "${endId}" not found in system`);
                }
                if (startId !== "current" && startId && !window.buildingData[startId]) {
                    throw new Error(`Building "${startId}" not found in system`);
                }

                fromSelect.value = startId || "";
                toSelect.value = endId || "";

                // Set tunnel mode if specified
                if (data.tunnel_mode) {
                    document.querySelector('input[name="path-type"][value="tunnel"]').checked = true;
                } else {
                    document.querySelector('input[name="path-type"][value="outdoor"]').checked = true;
                }

                // Set current time from API response
                const daySelect = document.getElementById('day-select');
                const timeInput = document.getElementById('time-input');
                daySelect.value = data.current_day.toString();
                timeInput.value = data.current_time;

                showNLStatus('✓ Route found! Calculating paths...', 'success');

                // Trigger pathfinding automatically
                setTimeout(() => {
                    getDirectionsBtn.click();
                }, 500);

            } catch (error) {
                console.error('NLP Error:', error);
                showNLStatus(`Error: ${error.message}`, 'error');
            } finally {
                // Reset button
                nlSubmitBtn.disabled = false;
                nlSubmitBtn.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Find Route';
            }
        });

        // Allow Enter key to submit
        nlInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                nlSubmitBtn.click();
            }
        });
    }

    function showNLStatus(message, type) {
        if (!nlStatus) return;

        nlStatus.classList.remove('hidden', 'text-green-600', 'text-red-600', 'text-blue-600');

        if (type === 'success') {
            nlStatus.classList.add('text-green-600');
        } else if (type === 'error') {
            nlStatus.classList.add('text-red-600');
        } else {
            nlStatus.classList.add('text-blue-600');
        }

        nlStatus.textContent = message;

        // Auto-hide success messages
        if (type === 'success') {
            setTimeout(() => {
                nlStatus.classList.add('hidden');
            }, 3000);
        }
    }

    // =========================================================================
    // Voice Assistant (Whisper transcription + course / building intent)
    // =========================================================================
    const VOICE_API = '/api/voice';

    const voiceToggle    = document.getElementById('voice-toggle');
    const voiceBody      = document.getElementById('voice-body');
    const voiceChevron   = document.getElementById('voice-chevron');
    const voiceMicBtn    = document.getElementById('voice-mic-btn');
    const voiceRecordInd = document.getElementById('voice-recording-indicator');
    const voiceHint      = document.getElementById('voice-hint');
    const voiceTransCard = document.getElementById('voice-transcript-card');
    const voiceTransText = document.getElementById('voice-transcript-text');
    const voiceConfBadge = document.getElementById('voice-confidence-badge');
    const voiceResult    = document.getElementById('voice-result');
    const voiceNavBtn    = document.getElementById('voice-navigate-btn');
    const voiceStatus    = document.getElementById('voice-status');

    let _mediaRecorder = null;
    let _audioChunks   = [];
    let _isRecording   = false;
    let _voiceNavDest  = null;

    // Toggle panel open / closed
    if (voiceToggle) {
        voiceToggle.addEventListener('click', () => {
            voiceBody.classList.toggle('hidden');
            voiceChevron.classList.toggle('rotate-180');
        });
    }

    function setRecordingUI(recording) {
        if (recording) {
            voiceMicBtn.classList.add('ring-4', 'ring-red-400');
            voiceMicBtn.innerHTML = '<i class="fa-solid fa-stop text-xl"></i>';
            voiceRecordInd.style.display = 'flex';
            if (voiceHint) voiceHint.textContent = 'Tap to stop';
        } else {
            voiceMicBtn.classList.remove('ring-4', 'ring-red-400');
            voiceMicBtn.innerHTML = '<i class="fa-solid fa-microphone text-xl"></i>';
            voiceRecordInd.style.display = 'none';
            if (voiceHint) voiceHint.textContent = 'Tap to start talking';
        }
    }

    function showVoiceStatus(msg, type = 'info') {
        if (!voiceStatus) return;
        voiceStatus.className = 'mt-2 text-xs text-center';
        if (type === 'error')   voiceStatus.classList.add('text-red-500');
        else if (type === 'success') voiceStatus.classList.add('text-green-600');
        else voiceStatus.classList.add('text-slate-500');
        voiceStatus.textContent = msg;
        voiceStatus.classList.remove('hidden');
    }

    function renderVoiceResult(data) {
        // ---- Transcript card ----
        if (data.transcription) {
            voiceTransText.textContent = `"${data.transcription}"`;
            voiceTransCard.classList.remove('hidden');

            const conf = data.confidence_pct ?? 0;
            voiceConfBadge.textContent = `${conf}% confident`;
            voiceConfBadge.className = 'text-xs font-bold px-2 py-0.5 rounded-full ';
            if (conf >= 80)      voiceConfBadge.className += 'bg-green-100 text-green-700';
            else if (conf >= 55) voiceConfBadge.className += 'bg-yellow-100 text-yellow-700';
            else                 voiceConfBadge.className += 'bg-orange-100 text-orange-700';
        }

        voiceResult.classList.remove('hidden');
        voiceNavBtn.classList.add('hidden');
        _voiceNavDest = null;

        // ---- Error with no transcription ----
        if (data.error && !data.transcription) {
            voiceResult.innerHTML = `
                <div class="bg-red-50 border border-red-200 rounded-xl p-3 flex items-start gap-2">
                    <i class="fa-solid fa-triangle-exclamation text-red-500 mt-0.5 shrink-0"></i>
                    <p class="text-sm text-red-700">${data.error}</p>
                </div>`;
            return;
        }

        // ---- Parse error (but we have a transcript) ----
        if (data.error) {
            voiceResult.innerHTML = `
                <div class="bg-yellow-50 border border-yellow-200 rounded-xl p-3">
                    <p class="text-sm text-yellow-700 font-medium">Couldn't match an intent</p>
                    <p class="text-xs text-yellow-600 mt-0.5">${data.error}</p>
                </div>`;
            return;
        }

        // ---- Building scan: list courses in building ----
        if (data.intent_type === 'building_scan') {
            voiceResult.innerHTML = `
                <div class="bg-blue-50 border border-blue-200 rounded-xl p-3 mb-1">
                    <div class="flex items-center gap-2">
                        <i class="fa-solid fa-building text-blue-600 shrink-0"></i>
                        <span class="font-bold text-blue-800 text-sm">${data.building_name}</span>
                    </div>
                </div>
                <div id="voice-courses-container" class="text-center py-2">
                    <i class="fa-solid fa-spinner fa-spin text-slate-300 text-sm"></i>
                </div>`;

            // Reuse the shared time-aware course renderer (same as Identify Building)
            fetchBuildingCourses(data.building_name, document.getElementById('voice-courses-container'));

            if (data.end) {
                _voiceNavDest = data.end;
                voiceNavBtn.classList.remove('hidden');
            }

        // ---- Course hop: matched course + locations ----
        } else if (data.intent_type === 'course_hop') {
            const course = data.matched_course || {};
            const locs   = data.locations || [];
            const confStr = data.course_confidence !== undefined
                ? ` · ${data.course_confidence}% match` : '';

            const locRows = locs.slice(0, 5).map(l => `
                <div class="flex items-center gap-2 text-xs text-slate-600 mt-1.5">
                    <i class="fa-solid fa-location-dot text-brand-red w-3 shrink-0"></i>
                    <span class="flex-1">${l.building || ''}${l.room ? ' · Rm ' + l.room : ''}</span>
                    <span class="text-slate-400 whitespace-nowrap">${l.start_time || ''} ${l.days || ''}</span>
                </div>`).join('');

            voiceResult.innerHTML = `
                <div class="bg-purple-50 border border-purple-200 rounded-xl p-3">
                    <div class="flex items-start gap-2 mb-1">
                        <i class="fa-solid fa-graduation-cap text-purple-600 mt-0.5 shrink-0"></i>
                        <div class="min-w-0">
                            <p class="font-bold text-purple-800 text-sm leading-tight">${course.title || 'Unknown course'}</p>
                            <p class="text-xs text-purple-500 mt-0.5">${course.course_code || ''}${confStr}</p>
                            ${data.extracted_topic
                                ? `<p class="text-xs text-purple-400 mt-0.5 italic">Topic: "${data.extracted_topic}"</p>`
                                : ''}
                        </div>
                    </div>
                    ${locRows || '<p class="text-xs text-purple-400 italic mt-1">No scheduled locations found.</p>'}
                </div>`;

            if (data.end) {
                _voiceNavDest = data.end;
                voiceNavBtn.classList.remove('hidden');
            }

        // ---- Pure navigation intent ----
        } else if (data.intent_type === 'navigation') {
            voiceResult.innerHTML = `
                <div class="bg-green-50 border border-green-200 rounded-xl p-3 flex items-center gap-2">
                    <i class="fa-solid fa-route text-green-600 shrink-0"></i>
                    <p class="text-sm text-green-700 font-medium">Route detected — filling in directions…</p>
                </div>`;

            const startId = data.start === 'CURRENT_LOCATION' ? 'current' : (data.start || '');
            const endId   = data.end || '';
            if (startId) fromSelect.value = startId;
            if (endId)   toSelect.value   = endId;
            if (data.current_day !== undefined) {
                document.getElementById('day-select').value = data.current_day.toString();
            }
            if (data.current_time) {
                document.getElementById('time-input').value = data.current_time;
            }
            if (startId && endId) {
                setTimeout(() => getDirectionsBtn.click(), 600);
            }
        }
    }

    async function startVoiceRecording() {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
            _audioChunks   = [];
            _mediaRecorder = new MediaRecorder(stream);

            _mediaRecorder.ondataavailable = (e) => {
                if (e.data.size > 0) _audioChunks.push(e.data);
            };
            _mediaRecorder.onstop = async () => {
                stream.getTracks().forEach(t => t.stop());
                const blob = new Blob(_audioChunks, { type: 'audio/webm' });
                await submitVoiceAudio(blob);
            };

            _mediaRecorder.start(200);
            _isRecording = true;
            setRecordingUI(true);
            voiceResult.classList.add('hidden');
            voiceTransCard.classList.add('hidden');
            voiceNavBtn.classList.add('hidden');
            voiceStatus.classList.add('hidden');
        } catch (err) {
            showVoiceStatus('Microphone access denied. Please allow microphone access.', 'error');
        }
    }

    function stopVoiceRecording() {
        if (_mediaRecorder && _isRecording) {
            _mediaRecorder.stop();
            _isRecording = false;
            setRecordingUI(false);
            showVoiceStatus('Processing…', 'info');
        }
    }

    async function submitVoiceAudio(blob) {
        const formData = new FormData();
        formData.append('audio', blob, 'recording.webm');
        voiceMicBtn.disabled = true;
        showVoiceStatus('Transcribing…', 'info');
        try {
            const resp = await fetch(VOICE_API, { method: 'POST', body: formData });
            const data = await resp.json();
            renderVoiceResult(data);
            voiceStatus.classList.add('hidden');
        } catch (err) {
            showVoiceStatus('Voice API offline or error — is the NLP server running?', 'error');
        } finally {
            voiceMicBtn.disabled = false;
        }
    }

    if (voiceMicBtn) {
        voiceMicBtn.addEventListener('click', () => {
            if (_isRecording) {
                stopVoiceRecording();
            } else {
                startVoiceRecording();
            }
        });
    }

    // "Navigate There" — auto-fill from/to and trigger pathfinding
    if (voiceNavBtn) {
        voiceNavBtn.addEventListener('click', () => {
            if (!_voiceNavDest) return;
            fromSelect.value = 'current';
            toSelect.value   = _voiceNavDest;
            setTimeout(() => getDirectionsBtn.click(), 300);
        });
    }

    // =========================================================================
    // Building Identifier (CAE + CNN ensemble via classify_api on port 5002)
    // =========================================================================
    // Same origin as the map (port 8000); run.py proxies to classify_api on 5002
    const CLASSIFY_API = '/api/classify';

    const classifierToggle   = document.getElementById('classifier-toggle');
    const classifierBody     = document.getElementById('classifier-body');
    const classifierChevron  = document.getElementById('classifier-chevron');
    const dropZone           = document.getElementById('drop-zone');
    const imageInput         = document.getElementById('image-input');
    const cameraInput        = document.getElementById('camera-input');
    const cameraBtn          = document.getElementById('camera-btn');
    const classifyBtn        = document.getElementById('classify-btn');
    const classifyResult     = document.getElementById('classify-result');
    const imagePreview       = document.getElementById('image-preview');
    const imagePreviewCont   = document.getElementById('image-preview-container');
    const dropPlaceholder    = document.getElementById('drop-placeholder');
    const imageFilename      = document.getElementById('image-filename');

    let selectedImageFile = null;

    // --- Toggle panel open / closed ---
    if (classifierToggle) {
        classifierToggle.addEventListener('click', () => {
            classifierBody.classList.toggle('hidden');
            classifierChevron.classList.toggle('rotate-180');
        });
    }

    // --- Show image preview once a file is selected ---
    const handleFileSelected = (file) => {
        if (!file || !file.type.startsWith('image/')) return;
        selectedImageFile = file;

        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            imageFilename.textContent = file.name;
            imagePreviewCont.classList.remove('hidden');
            dropPlaceholder.classList.add('hidden');
            classifyBtn.disabled = false;
            classifyResult.classList.add('hidden');
        };
        reader.readAsDataURL(file);
    };

    // Click on drop zone → open file picker
    if (dropZone) {
        dropZone.addEventListener('click', () => imageInput.click());
    }

    // Camera / Take Photo button → open camera file input
    if (cameraBtn) {
        cameraBtn.addEventListener('click', (e) => {
            e.stopPropagation(); // prevent dropZone click from also firing
            cameraInput.click();
        });
    }

    if (imageInput)  imageInput.addEventListener('change',  (e) => handleFileSelected(e.target.files[0]));
    if (cameraInput) cameraInput.addEventListener('change', (e) => handleFileSelected(e.target.files[0]));

    // Drag-and-drop
    if (dropZone) {
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('border-brand-red', 'bg-red-50');
        });
        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('border-brand-red', 'bg-red-50');
        });
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('border-brand-red', 'bg-red-50');
            handleFileSelected(e.dataTransfer.files[0]);
        });
    }

    // --- Identify Building ---
    if (classifyBtn) {
        classifyBtn.addEventListener('click', async () => {
            if (!selectedImageFile) return;

            // Loading state
            classifyBtn.disabled = true;
            classifyBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Identifying...';
            classifyResult.classList.add('hidden');

            const formData = new FormData();
            formData.append('image', selectedImageFile);

            try {
                const response = await fetch(CLASSIFY_API, { method: 'POST', body: formData });

                if (!response.ok) {
                    throw new Error(`API error ${response.status}`);
                }

                const data = await response.json();

                if (data.valid) {
                    // Build per-class confidence bars
                    const sortedClasses = Object.entries(data.class_probabilities || {})
                        .sort((a, b) => b[1] - a[1]);

                    const barsHtml = sortedClasses.map(([cls, prob]) => {
                        const pct = (prob * 100).toFixed(1);
                        const isTop = cls === data.building;
                        return `
                            <div class="flex items-center gap-2 text-xs ${isTop ? 'font-semibold text-slate-800' : 'text-slate-500'}">
                                <span class="w-36 truncate">${cls.replace(/_/g, ' ')}</span>
                                <div class="flex-1 bg-slate-100 rounded-full h-1.5">
                                    <div class="${isTop ? 'bg-green-500' : 'bg-slate-300'} h-1.5 rounded-full transition-all"
                                         style="width:${pct}%"></div>
                                </div>
                                <span class="w-10 text-right">${pct}%</span>
                            </div>`;
                    }).join('');

                    classifyResult.innerHTML = `
                        <div class="bg-green-50 border border-green-200 rounded-xl p-3">
                            <div class="flex items-center gap-2 mb-2">
                                <i class="fa-solid fa-building-columns text-green-600 text-lg"></i>
                                <span class="font-bold text-green-800 text-base">${data.building_display}</span>
                                <span class="ml-auto text-xs font-semibold text-green-700 bg-green-200 px-2 py-0.5 rounded-full">
                                    ${data.confidence_pct}
                                </span>
                            </div>
                            <div class="space-y-1.5">${barsHtml}</div>
                        </div>
                        <div id="classify-courses" class="mt-2 text-center py-2">
                            <i class="fa-solid fa-spinner fa-spin text-slate-300 text-sm"></i>
                        </div>`;

                    // Async fetch courses — fills #classify-courses when ready
                    fetchBuildingCourses(data.building_display, document.getElementById('classify-courses'));
                } else {
                    classifyResult.innerHTML = `
                        <div class="bg-red-50 border border-red-200 rounded-xl p-3 flex items-start gap-2">
                            <i class="fa-solid fa-triangle-exclamation text-red-500 mt-0.5 flex-shrink-0"></i>
                            <div>
                                <p class="font-semibold text-red-700 text-sm">Not a building image</p>
                                <p class="text-xs text-red-500 mt-0.5">${data.reason}</p>
                                ${data.anomaly_score !== undefined
                                    ? `<p class="text-xs text-red-400 mt-1">
                                           Anomaly score: ${data.anomaly_score.toFixed(4)}
                                           (below ${data.anomaly_score < 0 ? "0" : "threshold"} = rejected)
                                       </p>`
                                    : ''}
                            </div>
                        </div>`;
                }

            } catch (err) {
                classifyResult.innerHTML = `
                    <div class="bg-yellow-50 border border-yellow-200 rounded-xl p-3 flex items-start gap-2">
                        <i class="fa-solid fa-plug-circle-exclamation text-yellow-500 mt-0.5 flex-shrink-0"></i>
                        <div>
                            <p class="font-semibold text-yellow-700 text-sm">Classification API offline</p>
                            <p class="text-xs text-yellow-600 mt-0.5">
                                On the server, start classify_api (port 5002) and this map server
                                (port 8000). Only port 8000 needs SSH forwarding.
                            </p>
                        </div>
                    </div>`;
            } finally {
                classifyResult.classList.remove('hidden');
                classifyBtn.disabled = false;
                classifyBtn.innerHTML = '<i class="fa-solid fa-magnifying-glass"></i> Identify Building';
            }
        });
    }

    // -------------------------------------------------------------------------
    // Building courses helper (used by both Identify Building + Voice Assistant)
    // -------------------------------------------------------------------------
    async function fetchBuildingCourses(buildingDisplayName, container) {
        if (!container) return;
        try {
            const resp = await fetch('/api/courses', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ building: buildingDisplayName }),
            });
            const data = await resp.json();
            renderBuildingCourses(data, container);
        } catch (_) {
            container.innerHTML = '';
        }
    }

    function renderBuildingCourses(data, container) {
        const courses = data.courses || [];
        const dayName = data.current_day_name || '';
        const curTime = data.current_time || '';

        if (courses.length === 0) {
            container.innerHTML = `
                <p class="text-xs text-slate-400 italic text-center py-1">No scheduled courses found for this building.</p>`;
            return;
        }

        const badge = (status) => {
            const cfg = {
                ongoing:    ['LIVE',    'bg-green-100 text-green-700'],
                upcoming:   ['Soon',    'bg-yellow-100 text-yellow-700'],
                later_today:['Today',   'bg-blue-100 text-blue-700'],
                past_today: ['Done',    'bg-slate-100 text-slate-400'],
            };
            const [label, cls] = cfg[status] || ['', ''];
            return label ? `<span class="text-xs font-bold px-1.5 py-0.5 rounded ${cls} ml-auto shrink-0">${label}</span>` : '';
        };

        const row = (c) => `
            <div class="flex items-start gap-2 py-1.5 border-b border-slate-100 last:border-0">
                <div class="min-w-0 flex-1">
                    <div class="flex items-center gap-1.5">
                        <span class="text-xs font-mono font-semibold text-brand-red">${c.course_code}</span>
                        ${badge(c.status)}
                    </div>
                    <p class="text-xs text-slate-700 leading-snug mt-0.5">${c.title}</p>
                    <p class="text-xs text-slate-400 mt-0.5">Room ${c.room || '?'} &nbsp;·&nbsp; ${c.start_time}–${c.end_time} &nbsp;·&nbsp; ${c.days || '—'}</p>
                </div>
            </div>`;

        const todayCourses = courses.filter(c => c.status !== 'other_day');
        const otherCourses = courses.filter(c => c.status === 'other_day');

        let html = `
            <div class="border-t border-slate-200 pt-3 mt-1">
                <div class="flex items-center justify-between mb-2">
                    <p class="text-xs font-semibold text-slate-600 uppercase tracking-wider">
                        <i class="fa-solid fa-calendar-day text-brand-red mr-1"></i>Courses in Building
                    </p>
                    <span class="text-xs text-slate-400">${dayName} ${curTime}</span>
                </div>`;

        if (todayCourses.length > 0) {
            html += `<div class="max-h-56 overflow-y-auto rounded-lg">${todayCourses.map(row).join('')}</div>`;
            if (otherCourses.length > 0) {
                html += `
                    <details class="mt-2">
                        <summary class="text-xs text-slate-400 cursor-pointer select-none hover:text-slate-600 py-1">
                            <i class="fa-solid fa-chevron-right text-xs mr-1"></i>${otherCourses.length} more courses (other days)
                        </summary>
                        <div class="mt-1 max-h-40 overflow-y-auto rounded-lg">${otherCourses.map(row).join('')}</div>
                    </details>`;
            }
        } else {
            // No courses match today — show all with no today filter
            html += `
                <p class="text-xs text-slate-400 italic mb-1">No classes scheduled today. Showing all sessions:</p>
                <div class="max-h-56 overflow-y-auto rounded-lg">${courses.map(row).join('')}</div>`;
        }

        html += `</div>`;
        container.innerHTML = html;
    }
});
