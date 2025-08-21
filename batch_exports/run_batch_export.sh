#!/bin/bash

# Batch export script for running multiple data exports sequentially
# Each export will run regardless of whether the previous one succeeded or failed
# Tracks success/failure of individual exports and reports summary at the end

# Enable pipefail so pipelines return exit code of first failed command
set -o pipefail

# Define arrays for session parameters
session_start_times=(
  3833122526598
  3832604827597
  3832523516180
  3832433151864
  3832003544063
  3833643399314
  3833563300374
  3833563300374
  3833125858039
  3831749303755
  3833206668351
  # Add more session start times here
)

electrode_ids=(
  1
  1
  1
  1
  1
  1
  1
  2
  1
  2
  2
  # Add more electrode IDs here
)

brain_areas=(
  "V2"
  "V2"
  "V2_V3d"
  "V1"
  "V1"
  "VLPFC"
  "TPO"
  "V1"
  "V1_V2"
  "MT"
  "V3d"
  # Add more brain areas here
)

# Ensure all arrays have the same length
if [ ${#session_start_times[@]} -ne ${#electrode_ids[@]} ] || [ ${#session_start_times[@]} -ne ${#brain_areas[@]} ]; then
  echo "Error: Arrays must have the same length"
  exit 1
fi

# Initialize tracking arrays
successful_exports=()
failed_exports=()
skipped_exports=()

# Loop through all sessions and run exports
for i in "${!session_start_times[@]}"; do
  session_id="${session_start_times[$i]}_${electrode_ids[$i]}_${brain_areas[$i]}"
  echo "Running export for session_start_time=${session_start_times[$i]}, electrode_id=${electrode_ids[$i]}, brain_area=${brain_areas[$i]}"
  
  # Run the export command with real-time output and capture exit code
  uv run python src/data_export/scripts/export.py \
    session.session_start_time="${session_start_times[$i]}" \
    export.output_base_dir="/mnt/stor02/enigma/modeling_pipeline/export/goliath_malachi_v0_2_0/" \
    screen.save_as_normalized=true \
    screen.dtype=float16 \
    session.electrode_id="${electrode_ids[$i]}" \
    session.brain_area="${brain_areas[$i]}" 2>&1 | tee /tmp/export_output_${i}.log
  
  # Capture the exit code (with pipefail, this gets the Python script's exit code)
  exit_code=$?
  
  if [ $exit_code -eq 0 ]; then
    # Check if it was skipped due to existing complete export
    if grep -q "already completed.*skipping" /tmp/export_output_${i}.log; then
      echo "Export was skipped (already completed) for ${session_id}"
      skipped_exports+=("${session_id}")
    else
      echo "Export succeeded for ${session_id}"
      successful_exports+=("${session_id}")
    fi
  else
    echo "Export failed for ${session_id}, continuing with next export..."
    failed_exports+=("${session_id}")
  fi
  
  # Clean up temporary log file
  rm -f /tmp/export_output_${i}.log
  
  echo "----------------------------------------"
done

# Print comprehensive summary
echo "========================================"
echo "BATCH EXPORT SUMMARY"
echo "========================================"
echo "Total sessions processed: ${#session_start_times[@]}"
echo "Successful exports: ${#successful_exports[@]}"
echo "Failed exports: ${#failed_exports[@]}"
echo "Skipped exports (already complete): ${#skipped_exports[@]}"
echo ""

if [ ${#successful_exports[@]} -gt 0 ]; then
  echo "Successful exports:"
  for export in "${successful_exports[@]}"; do
    echo "  ✓ ${export}"
  done
  echo ""
fi

if [ ${#skipped_exports[@]} -gt 0 ]; then
  echo "Skipped exports (already complete):"
  for export in "${skipped_exports[@]}"; do
    echo "  ↷ ${export}"
  done
  echo ""
fi

if [ ${#failed_exports[@]} -gt 0 ]; then
  echo "Failed exports:"
  for export in "${failed_exports[@]}"; do
    echo "  ✗ ${export}"
  done
  echo ""
fi

echo "All exports completed."
