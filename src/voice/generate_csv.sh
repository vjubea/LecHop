#!/bin/bash

# Define the target directory and output file
TARGET_DIR="carleton_audio"
OUTPUT_CSV="metadata.csv"

# Check if the directory actually exists
if [ ! -d "$TARGET_DIR" ]; then
  echo "Error: Directory '$TARGET_DIR' not found!"
  exit 1
fi

# Initialize the CSV with the required headers
echo "file_name,transcription" > "$OUTPUT_CSV"

# Loop through all audio files in the directory, sorting them alphabetically
for filepath in $(ls "$TARGET_DIR"/*.m4a | sort); do
  
  # Extract just the filename (e.g., Anas_course_01.m4a) instead of the full path
  filename=$(basename "$filepath")
  
  # Append the filename followed by a comma to the CSV
  echo "$filename," >> "$OUTPUT_CSV"

done

echo "Done: successfully listed files into $OUTPUT_CSV"