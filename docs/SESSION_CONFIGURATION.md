# Session Configuration Guide

_This was written by Claude._

The neural data export script supports two modes for specifying session information:

1. **Manual Configuration**: Explicitly specify all session details
2. **Auto-Discovery**: Automatically discover session information from the database using only `session_start_time`

## Manual Configuration

This is the traditional method where you explicitly specify all required session information.

### Example: Single Probe Session
```yaml
# @package session

name: "Goliath Pilot session"
session_start_time: 3831749303755
stim_path: null
spike_path: "/mnt/stor02/enigma/pipeline_output/Goliath/FreeViewingVideoExperiment/2025-06-02_15-48-23/spike_sorting/probe_2_2/03_sorting/sorter_output"
train_tier: null
test_tier: null
subject_id: 37
```

### Example: Multi-Probe Session
```yaml
# @package session

name: "Goliath Pilot multiprobe session"
session_start_time: 3833563300374
stim_path: null
spike_path:
  - "/mnt/stor02/enigma/pipeline_output/Goliath/FreeViewingVideoExperiment/2025-06-23_15-41-40/spike_sorting/probe_2_1/03_sorting/sorter_output"
  - "/mnt/stor02/enigma/pipeline_output/Goliath/FreeViewingVideoExperiment/2025-06-23_15-41-40/spike_sorting/probe_2_2/03_sorting/sorter_output"
train_tier: null
test_tier: null
subject_id: 37
```

## Auto-Discovery Configuration

This method automatically discovers session information from the database using DataJoint queries. You only need to specify the `session_start_time` and optionally some database restrictions.

### Basic Auto-Discovery
```yaml
# @package session

auto_discover: true
session_start_time: 3833563300374
```

### Auto-Discovery with Database Restrictions
```yaml
# @package session

auto_discover: true
session_start_time: 3833563300374

# Optional: Additional database restrictions
database_restrictions:
  correct_trials: ">0"
  session_datetime:
    min: "2024-01-01"
    max: "2024-12-31"
```

### Auto-Discovery with Custom Mappings
```yaml
# @package session

auto_discover: true
session_start_time: 3833563300374

# Optional: Custom subject ID to animal name mapping
subject_to_animal:
  "35": "Malachi"
  "37": "Goliath"
  "42": "NewAnimal"

# Optional: Override auto-discovered values
name: "Custom session name"
```

## What Gets Auto-Discovered

When using "auto-discovery", the following information is automatically retrieved from the database:

1. **spike_path**: Constructed from `session_path`, `slot_id`, `port_id`, and subject mapping
2. **stim_path**: Retrieved directly from the database (if available)
3. **subject_id**: Retrieved from the database
4. **name**: Auto-generated or manually specified

The script performs a query equivalent to:
```python
query = (
    acq.Sessions * acq.Ephys * acq.MultiNPTimeToTimestamps * 
    acq.Stimulation * acq.BehaviorTraces & 
    {"session_start_time": session_start_time}
)
```

## Database Requirements

Auto-discovery requires:
1. Valid database credentials
2. The session must exist in the joined tables mentioned above

## Usage Examples

### Using Auto-Discovery in Main Config
```yaml
# @package _global_

defaults:
  - session: auto_discovery_example  # Points to auto-discovery session config
  - quality: strict
  - _self_

database:
  host: "your-database-host"
  user: "your-username"
  password: "your-password"
  schema_name: "your-schema"

# ... rest of your export configuration
```

### Using Manual Configuration in Main Config
```yaml
# @package _global_

defaults:
  - session: goliath_pilot  # Points to manual session config
  - quality: strict
  - _self_

database:
  # ... database config
  # Still needed for probe parameter queries
```
