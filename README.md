# data-export

Export scripts to bridge between experimental data and modelling-ready datasets.

## Installation

To install the package in development mode:

```bash
uv pip install -e .
```

## Schema

This project now includes Pydantic models for configuration validation in the `src/data_export/schema/` directory.
The models help ensure configuration correctness and provide better IDE support.

## Environment Variables

Create a `.env` file in the project root based on `.env.example` to store your DataJoint credentials:

```bash
cp .env.example .env
```

Then edit the `.env` file to add your credentials:

```
DJ_USER=your_username
DJ_PASS=your_password
```

The application will automatically load these environment variables.

## Usage with uv

```bash
# Install dependencies
uv sync

# Install development dependencies (including ruff and mypy)
uv sync --extra dev

# Run unified export with config (neural data only)
uv run python src/data_export/scripts/export.py

# Override config parameters
uv run python src/data_export/scripts/export.py export.target_sampling_rate=50

# Run with gaze and screen data export enabled
# (requires additional config parameters for gaze/screen data paths)
uv run python src/data_export/scripts/export.py session.export_gaze=true session.export_screen=true

# Example with a custom session config (using auto-discovery mode)
# This example exports data for a session identified by session_start_time and electrode_id
uv run python src/data_export/scripts/export.py \
  session.session_start_time=3829324039331 \
  session.electrode_id=1 \
  export.export_suffix=auto_discovery_example
```

Create your own database config in `configs/database/user_<your_username>.yaml` with your credentials.
Alternatively, you can set `DJ_USER` and `DJ_PASS` environment variables.

## Convenience Functions

The package includes convenience functions for accessing neural data without running the full export pipeline.
These functions are available in `src/data_export/convenience/neural.py` and can be imported as:

```python
from data_export.convenience.neural import discover_spike_path, get_neural_data
```

See the notebooks in `notebooks/convenience/` for examples of how to use these functions.

## Development Tools

This project uses `ruff` for formatting and linting.

### Running Ruff

```bash
# Install development dependencies
uv sync --extra dev

# Check for formatting and linting issues
uv run ruff check .

# Automatically fix formatting and linting issues
uv run ruff check . --fix

# Format code
uv run ruff format .
```

## Batch Exports

For running multiple exports sequentially, see the `batch_exports/` directory which contains scripts for batch processing.

## Structure

The project is now organized with a unified export script (`src/data_export/scripts/export.py`) that can export neural, gaze, and screen data.
Utility functions have been moved to separate modules in `src/data_export/scripts/modules/` for better organization.

## Configuration

The project uses hierarchical YAML configuration files located in the `configs/` directory:

- `configs/unified_export.yaml` - Main configuration file that includes other configs
- `configs/session/` - Session-specific configurations
- `configs/quality/` - Quality threshold configurations
- `configs/database/` - Database connection configurations
- `configs/screen/` - Screen export parameters
- `configs/gaze/` - Gaze export parameters

You can customize these configurations for your specific needs.
The output directory follows the format: `animalID_sessionStartTime_portID` (e.g., `35_3829324039331_1`).

## Auto-Discovery Mode

The export script supports auto-discovery mode for sessions identified by `session_start_time` and `electrode_id`.
When these parameters are provided in the session config, the script will automatically discover the session information from the database.


