#!/usr/bin/env python
"""
Unified Data Export Script
Exports neural, gaze, and screen data with configurable parameters.
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Tuple

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf, open_dict
from pydantic import ValidationError

# Add the project root to the path so we can import schema and modules
sys.path.append(str(Path(__file__).parent.parent))

# Import our utility modules
from scripts.modules.gaze_utils import export_gaze_data
from scripts.modules.neural_utils import (
    export_neural_data,
    is_auto_discovery_mode,
    setup_database,
    setup_logging,
    validate_config_with_pydantic,
    validate_session_config,
)
from scripts.modules.screen_utils import export_screen_data

# Set up logging
logger = logging.getLogger(__name__)


def find_path_with_timestamp_tolerance(base_template: str, ephys_time: str, tolerance_seconds: int = 1) -> str:
    """
    Find a file/directory path with timestamp tolerance to handle timing discrepancies.

    Args:
        base_template: Path template with {ephys_time} placeholder
        ephys_time: Target timestamp string (e.g., "2025-06-11_14-51-55")
        tolerance_seconds: Tolerance in seconds for timestamp matching (default: 1)

    Returns:
        str: The first existing path found, or the original path if none found

    Logs warnings when exact match is not found but alternative is used.
    """
    # Try exact match first
    exact_path = base_template.format(ephys_time=ephys_time)
    if os.path.exists(exact_path):
        return exact_path

    logger.warning(f"Exact timestamp path not found: {exact_path}")

    # Parse the timestamp and create ±tolerance_seconds variants
    try:
        # Split timestamp: "2025-06-11_14-51-55" -> "2025-06-11_14-51", "55"
        datetime_part, second_str = ephys_time.rsplit("-", 1)
        sec_int = int(second_str)

        # Try variants within tolerance range
        tested_variants = []
        for delta in range(-tolerance_seconds, tolerance_seconds + 1):
            if delta == 0:  # Skip exact match (already tried)
                continue

            new_sec = sec_int + delta
            if 0 <= new_sec <= 59:  # Valid second range
                new_sec_str = f"{new_sec:02d}"
                variant_time = f"{datetime_part}-{new_sec_str}"
                variant_path = base_template.format(ephys_time=variant_time)
                tested_variants.append(variant_time)

                if os.path.exists(variant_path):
                    logger.warning(f"Using timestamp variant {variant_time} instead of exact {ephys_time}")
                    logger.info(f"Found alternative path: {variant_path}")
                    return variant_path

        # Log all tested variants for debugging
        logger.error(f"No valid path found within ±{tolerance_seconds}s tolerance. Tested variants: {tested_variants}")

    except (ValueError, IndexError) as e:
        logger.error(f"Failed to parse timestamp {ephys_time}: {e}")

    # Return original path if no alternatives found (will likely cause downstream error)
    logger.error(f"Returning original non-existent path: {exact_path}")
    return exact_path


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, tuple) and any(isinstance(x, np.integer) or isinstance(x, np.floating) for x in obj):
            return tuple(
                int(x) if isinstance(x, np.integer) else float(x) if isinstance(x, np.floating) else x for x in obj
            )
        return super().default(obj)


def auto_discover_session_info(cfg: DictConfig, db_modules: Tuple) -> DictConfig:
    """
    Auto-discover session information from database using session_start_time and electrode_id.

    Args:
        cfg: Configuration with session_start_time and electrode_id
        db_modules: Database modules (acq, ephys, stim)

    Returns:
        Updated configuration with discovered session information
    """
    if db_modules is None:
        raise ValueError("Database connection required for auto-discovery mode")

    acq, ephys, stim = db_modules

    # Get session_start_time and electrode_id from config
    session_start_time = cfg.session.session_start_time
    electrode_id = cfg.session.electrode_id
    restrictions = cfg.session.get("database_restrictions", {})

    logger.info(
        f"Auto-discovering session information for session_start_time: {session_start_time}, electrode_id: {electrode_id}"
    )

    base_query = acq.Sessions * acq.Ephys * acq.MultiNPTimeToTimestamps * acq.Stimulation * acq.BehaviorTraces

    # Apply session_start_time restriction
    query = base_query & {"session_start_time": session_start_time}

    # Apply electrode_id restriction
    query = query & {"port_id": electrode_id}

    # Apply additional restrictions if provided
    for key, value in restrictions.items():
        try:
            if isinstance(value, dict):
                # Handle range restrictions like date_min/date_max
                for op, val in value.items():
                    if op == "min":
                        query = query & f'{key}>="{val}"'
                    elif op == "max":
                        query = query & f'{key}<="{val}"'
                    else:
                        query = query & {f"{key}__{op}": val}
            else:
                # Handle direct restrictions (including comparison operators)
                if isinstance(value, str) and any(op in value for op in [">", "<", "=", "!="]):
                    query = query & f"{key}{value}"
                else:
                    query = query & {key: value}
        except Exception as e:
            logger.warning(f"Failed to apply database restriction {key}={value}: {e}")
            continue

    # Fetch session data
    sessions = query.fetch(as_dict=True)

    if not sessions:
        raise ValueError(
            f"No sessions found for session_start_time {session_start_time} with electrode_id {electrode_id} and given restrictions"
        )

    logger.info(f"Found {len(sessions)} session record(s)")

    # Process session information
    session_info = {
        "session_start_time": session_start_time,
        "electrode_id": electrode_id,
        "name": f"Auto-discovered session {session_start_time}",
        "subject_id": sessions[0]["subject_id"],  # Should be consistent across probes
    }

    # Extract stimulus path (should be the same across all sessions/probes)
    stim_paths = [s.get("stim_path") for s in sessions if s.get("stim_path")]
    if stim_paths:
        stim_path = stim_paths[0]
        stim_path = f"/mnt/stor01{stim_path}/FreeViewingVideoExperimentSynched.mat"
        session_info["stim_path"] = stim_path  # Use first non-null stim_path
        logger.info(f"Found stimulus path: {session_info['stim_path']}")
    else:
        session_info["stim_path"] = None
        logger.info("No stimulus path found")

    # Extract behavior path and offset
    beh_paths = [s.get("beh_path") for s in sessions if s.get("beh_path")]
    if beh_paths:
        session_info["beh_path"] = beh_paths[0]  # Use first non-null beh_path
        logger.info(f"Found behavior path: {session_info['beh_path']}")
    else:
        session_info["beh_path"] = None
        logger.info("No behavior path found")

    # Calculate behavior offset
    if sessions[0].get("beh_start_time") and sessions[0].get("session_start_time"):
        session_info["beh_offset"] = sessions[0]["beh_start_time"] - sessions[0]["session_start_time"]
        logger.info(f"Calculated behavior offset: {session_info['beh_offset']}")
    else:
        session_info["beh_offset"] = 0
        logger.info("No behavior offset found, using 0")

    # Determine animal name from subject_id
    animal_map = cfg.session.get("subject_to_animal", {"35": "Malachi", "37": "Goliath"})
    animal = animal_map.get(str(session_info["subject_id"]), f"Subject_{session_info['subject_id']}")

    # Build spike path for single electrode export with fuzzy timestamp matching
    session = sessions[0]  # We're only exporting single electrode
    session_path = session["session_path"]
    ephys_time = session_path.split("/")[-1]
    probe = f"probe_{session['slot_id']}_{session['port_id']}"

    # Use fuzzy matching for spike path with configurable tolerance
    tolerance = cfg.session.get("timestamp_tolerance_seconds", 1)
    spike_path_template = "/mnt/stor02/enigma/pipeline_output/{animal}/FreeViewingVideoExperiment/{ephys_time}/spike_sorting/{probe}/03_sorting/sorter_output"
    base_template = spike_path_template.format(animal=animal, probe=probe, ephys_time="{ephys_time}")

    spike_path = find_path_with_timestamp_tolerance(base_template, ephys_time, tolerance)
    session_info["spike_path"] = spike_path
    logger.info(f"Discovered spike path: {spike_path}")

    # Set default values for optional fields
    session_info["train_tier"] = cfg.session.get("train_tier", None)
    session_info["test_tier"] = cfg.session.get("test_tier", None)

    # Update the configuration using OmegaConf merge
    # First, create a new session config dict with discovered values
    discovered_session = OmegaConf.create({"session": session_info})

    # Create a copy of the original config and merge the discovered session info
    updated_cfg = cfg.copy()

    # Temporarily disable struct mode to allow new keys
    with open_dict(updated_cfg):
        updated_cfg = OmegaConf.merge(updated_cfg, discovered_session)

    logger.info(f"Auto-discovery completed for {animal} session with electrode ID {electrode_id}")
    return updated_cfg


@hydra.main(version_base=None, config_path="../configs", config_name="unified_export")
def main(cfg: DictConfig) -> None:
    """Main export function."""
    # Set up environment
    os.environ["ENABLE_NPYX_CACHE"] = "false"

    # Validate configuration with Pydantic models
    try:
        validate_config_with_pydantic(cfg)
        logger.info("Configuration validated successfully with Pydantic models")
        # Pretty print the validated config
    except ValidationError as e:
        logger.error(f"Configuration validation failed: {e}")
        raise

    db_modules = setup_database(cfg)

    if is_auto_discovery_mode(cfg):
        logger.info("Querying database for session information")
        cfg = auto_discover_session_info(cfg, db_modules)

    # Validate session configuration using Pydantic model
    validate_session_config(cfg)

    from pprint import pprint

    pprint(OmegaConf.to_container(cfg, resolve=True))

    # Set up output directories
    # Save export data and logs in separate locations
    # Create new output directory name format: animalID_sessionStartTime_portID
    subject_id = cfg.session.subject_id
    session_start_time = cfg.session.session_start_time
    electrode_id = cfg.session.electrode_id
    brain_area = cfg.session.brain_area
    output_dir_name = f"{subject_id}_{session_start_time}_{electrode_id}_{brain_area}"

    output_dir = Path(cfg.export.output_base_dir) / output_dir_name
    output_dir.mkdir(exist_ok=True, parents=True)

    # dump a json meta file with session information
    # Add entire config also to this meta file
    meta_path = output_dir / "meta.json"
    meta_data = {"data_key": output_dir_name, "config": OmegaConf.to_container(cfg, resolve=True)}
    with open(meta_path, "w") as f:
        json.dump(meta_data, f, indent=4, cls=NumpyEncoder)

    # Create separate log directory in a different location
    log_base_dir = Path(cfg.export.output_base_dir).parent / "export_logs"
    session_log_dir = log_base_dir / output_dir_name / str(cfg.export.export_suffix)
    session_log_dir.mkdir(exist_ok=True, parents=True)

    # Set up comprehensive logging
    session_name = f"{cfg.session.session_start_time}"
    setup_logging(session_log_dir, session_name)

    logger.info(f"Starting data export with config: {cfg.session.name}")
    logger.info(f"Export data will be saved to: {output_dir}")
    logger.info(f"Logs and reports will be saved to: {session_log_dir}")

    # Validate configuration constraints using Pydantic model
    if cfg.export.compute_report and not cfg.export.use_stability_criteria:
        raise ValueError(
            "compute_report=True requires use_stability_criteria=True. "
            "Stability metrics are needed for comprehensive reporting but are expensive to compute. "
            "Set use_stability_criteria=True or compute_report=False."
        )

    # Validate functional criteria availability (but we won't use functional criteria since there are no test responses)
    if cfg.export.use_functional_criteria and cfg.session.stim_path is None:
        logger.warning(
            "Functional criteria requested but no stimulus data available. "
            "Functional filtering will be skipped. Consider setting use_functional_criteria: false."
        )

    export_neural_data(cfg, db_modules, output_dir, cfg, session_log_dir)

    # Export gaze data if requested
    if hasattr(cfg.session, "export_gaze") and cfg.session.export_gaze:
        logger.info("Exporting gaze data...")
        try:
            # Adjust behavior path for mount directory
            beh_path = cfg.session.beh_path
            if hasattr(cfg.gaze, "behavior_mnt_dir") and beh_path:
                beh_path = beh_path.replace("/raw/", cfg.gaze.behavior_mnt_dir)

            export_gaze_data(cfg, output_dir, cfg.session.stim_path, beh_path, cfg.session.beh_offset)
            logger.info("Gaze data export completed successfully.")
        except Exception as e:
            logger.error(f"Failed to export gaze data: {e}")

    # Export screen data if requested
    if hasattr(cfg.session, "export_screen") and cfg.session.export_screen:
        logger.info("Exporting screen data...")
        try:
            export_screen_data(cfg, output_dir, cfg.session.stim_path)
            logger.info("Screen data export completed successfully.")
        except Exception as e:
            logger.error(f"Failed to export screen data: {e}")

    logger.info(f"Export completed successfully. Data saved to: {output_dir}")
    logger.info("Summary: See log directory for detailed export information.")


if __name__ == "__main__":
    main()
