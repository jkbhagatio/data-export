# data-export

Export scripts to bridge between experimental data and modelling-ready datasets.

## Schema

This project now includes Pydantic models for configuration validation in the `schema/` directory.
The models help ensure configuration correctness and provide better IDE support.

## Usage with uv

```bash
# Install dependencies
uv sync

# Run export with config
uv run python scripts/export_neural_data.py --config-name=malachi_multiprobe_export_example

# Override config parameters
uv run python scripts/export_neural_data.py --config-name=goliath_export_example export.target_sampling_rate=50
```

Create your own database config in `configs/database/user_<username>.yaml` with your credentials.
