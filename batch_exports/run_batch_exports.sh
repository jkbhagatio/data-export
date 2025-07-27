#!/bin/bash

# Batch export script for running multiple data exports sequentially
# Each export will run regardless of whether the previous one succeeded or failed

# Define arrays for session parameters
session_start_times=(
  3832604827597
  3832523516180
  3832433151864
  3832003544063
  3833643399314
  3833563300374
  3833563300374
  3833125858039
  # Add more session start times here
)

electrode_ids=(
  1
  1
  1
  1
  1
  1
  2
  1
  # Add more electrode IDs here
)

brain_areas=(
  "V2"
  "V2_V3d"
  "V1"
  "V1"
  "VLPFC"
  "TPO"
  "V1"
  "V1_V2"
  # Add more brain areas here
)

# Ensure all arrays have the same length
if [ ${#session_start_times[@]} -ne ${#electrode_ids[@]} ] || [ ${#session_start_times[@]} -ne ${#brain_areas[@]} ]; then
  echo "Error: Arrays must have the same length"
  exit 1
fi

# Loop through all sessions and run exports
for i in "${!session_start_times[@]}"; do
  echo "Running export for session_start_time=${session_start_times[$i]}, electrode_id=${electrode_ids[$i]}, brain_area=${brain_areas[$i]}"
  
  # Run the export command
  uv run python scripts/export.py \
    session.session_start_time="${session_start_times[$i]}" \
    session.electrode_id="${electrode_ids[$i]}" \
    session.brain_area="${brain_areas[$i]}"
  
  # Check if the command succeeded or failed
  if [ $? -eq 0 ]; then
    echo "Export succeeded for session_start_time=${session_start_times[$i]}, electrode_id=${electrode_ids[$i]}, brain_area=${brain_areas[$i]}"
  else
    echo "Export failed for session_start_time=${session_start_times[$i]}, electrode_id=${electrode_ids[$i]}, brain_area=${brain_areas[$i]}, continuing with next export..."
  fi
  
  echo "----------------------------------------"
done

echo "All exports completed."