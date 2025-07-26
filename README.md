# data-export

Export scripts to bridge between experimental data and modelling-ready datasets.

## Schema

This project now includes Pydantic models for configuration validation in the `schema/` directory.
The models help ensure configuration correctness and provide better IDE support.

## Usage with uv

```bash
# Install dependencies
uv sync

# Run unified export with config (neural data only)
uv run python scripts/export.py --config-name=goliath_unified_export

# Override config parameters
uv run python scripts/export.py --config-name=goliath_unified_export export.target_sampling_rate=50

# Run with gaze and screen data export enabled
# (requires additional config parameters for gaze/screen data paths)
uv run python scripts/export.py --config-name=goliath_unified_export session.export_gaze=true session.export_screen=true
```

Create your own database config in `configs/database/user_<username>.yaml` with your credentials.

## Structure

The project is now organized with a unified export script (`scripts/export.py`) that can export neural, gaze, and screen data.
Utility functions have been moved to separate modules in `scripts/modules/` for better organization.

## Configuration

The project uses hierarchical YAML configuration files located in the `configs/` directory:

- `configs/session/` - Session-specific configurations
- `configs/quality/` - Quality threshold configurations
- `configs/database/` - Database connection configurations
- `configs/screen/` - Screen export parameters
- `configs/gaze/` - Gaze export parameters

You can customize these configurations for your specific needs.
