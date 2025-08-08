# Batch Exports

This directory contains scripts for running batch exports of neural data with different session configurations.

## Usage

1. Edit the `run_batch_exports.sh` script to add your session parameters:
   - Add session start times to the `session_start_times` array
   - Add corresponding electrode IDs to the `electrode_ids` array
   - Add corresponding brain areas to the `brain_areas` array

2. Run the script:
   ```bash
   ./batch_exports/run_export_buggy_sessions.sh
   ```

The script will run each export sequentially, continuing to the next even if one fails, and provide a comprehensive summary at the end.

## Example Output

```
========================================
BATCH EXPORT SUMMARY
========================================
Total sessions processed: 4
Successful exports: 1
Failed exports: 1  
Skipped exports (already complete): 2

Successful exports:
  ✓ 3832523516180_1_V2_V3d

Skipped exports (already complete):
  ↷ 3831749303755_2_MT
  ↷ 3833122526598_1_V2

Failed exports:
  ✗ 3833125858039_1_V1_V2
```

## Scripts

## Example

An example script with sample data is provided in `example_run_batch_exports.sh` to demonstrate the format.
