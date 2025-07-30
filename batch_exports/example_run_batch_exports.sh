#!/bin/bash

# Example batch export script with sample data
# This is a copy of the main script with example values filled in

# Define arrays for session parameters
session_start_times=(
  3831749303755
  3833122526598
  3829324039331
)

electrode_ids=(
  2
  1
  3
)

brain_areas=(
  "MT"
  "V2"
  "V1"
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