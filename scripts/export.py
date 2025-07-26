#!/usr/bin/env python
"""
Unified Data Export Script
Exports neural, gaze, and screen data with configurable parameters.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

# Add the project root to the path so we can import schema and modules
sys.path.append(str(Path(__file__).parent.parent))

import datajoint as dj
import hydra
import numpy as np
import pandas as pd
import yaml
from omegaconf import DictConfig, OmegaConf, open_dict
from pydantic import ValidationError
from tqdm import tqdm

# Import our utility modules
from scripts.modules.neural_utils import (
    export_neural_data,
    is_auto_discovery_mode,
    setup_database,
    setup_logging,
    validate_config_with_pydantic,
    validate_session_config,
)
from scripts.modules.gaze_utils import export_gaze_data
from scripts.modules.screen_utils import export_screen_data

# Set up logging
logger = logging.getLogger(__name__)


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

    logger.info(f"Auto-discovering session information for session_start_time: {session_start_time}, electrode_id: {electrode_id}")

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
        raise ValueError(f"No sessions found for session_start_time {session_start_time} with electrode_id {electrode_id} and given restrictions")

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
        session_info["stim_path"] = stim_paths[0]  # Use first non-null stim_path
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

    # Build spike path for single electrode export
    session = sessions[0]  # We're only exporting single electrode
    session_path = session["session_path"]
    ephys_time = session_path.split("/")[-1]
    probe = f"probe_{session['slot_id']}_{session['port_id']}"
    
    spike_path = f"/mnt/stor02/enigma/pipeline_output/{animal}/FreeViewingVideoExperiment/{ephys_time}/spike_sorting/{probe}/03_sorting/sorter_output"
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
        config_model = validate_config_with_pydantic(cfg)
        logger.info("Configuration validated successfully with Pydantic models")
        # Pretty print the validated config
        logger.info("Validated configuration:")
        logger.info(OmegaConf.to_yaml(config_model))
    except ValidationError as e:
        logger.error(f"Configuration validation failed: {e}")
        raise

    db_modules = setup_database(cfg)

    if is_auto_discovery_mode(cfg):
        logger.info("Querying database for session information")
        cfg = auto_discover_session_info(cfg, db_modules)

    # Validate session configuration using Pydantic model
    validate_session_config(cfg)

    # Set up output directories
    # Save export data and logs in separate locations
    # Create new output directory name format: animalID_sessionStartTime_portID
    subject_id = config_model.session.subject_id
    session_start_time = config_model.session.session_start_time
    electrode_id = config_model.session.electrode_id
    output_dir_name = f"{subject_id}_{session_start_time}_{electrode_id}"
    
    output_dir = Path(config_model.export.output_base_dir) / output_dir_name
    output_dir.mkdir(exist_ok=True, parents=True)

    # Create separate log directory in a different location
    log_base_dir = Path(config_model.export.output_base_dir).parent / "export_logs"
    session_log_dir = (
        log_base_dir / output_dir_name / str(config_model.export.export_suffix)
    )
    session_log_dir.mkdir(exist_ok=True, parents=True)

    # Set up comprehensive logging
    session_name = f"{config_model.session.session_start_time}"
    setup_logging(session_log_dir, session_name)

    logger.info(f"Starting data export with config: {config_model.session.name}")
    logger.info(f"Export data will be saved to: {output_dir}")
    logger.info(f"Logs and reports will be saved to: {session_log_dir}")

    # Validate configuration constraints using Pydantic model
    if config_model.export.compute_report and not config_model.export.use_stability_criteria:
        raise ValueError(
            "compute_report=True requires use_stability_criteria=True. "
            "Stability metrics are needed for comprehensive reporting but are expensive to compute. "
            "Set use_stability_criteria=True or compute_report=False."
        )

    # Validate functional criteria availability (but we won't use functional criteria since there are no test responses)
    if config_model.export.use_functional_criteria and config_model.session.stim_path is None:
        logger.warning(
            "Functional criteria requested but no stimulus data available. "
            "Functional filtering will be skipped. Consider setting use_functional_criteria: false."
        )

    # Process neural data export
    export_neural_data(cfg, db_modules, output_dir, config_model, session_log_dir)

    # Export gaze data if requested
    if hasattr(config_model.session, 'export_gaze') and config_model.session.export_gaze:
        logger.info("Exporting gaze data...")
        try:
            # Adjust behavior path for mount directory
            beh_path = config_model.session.beh_path
            if hasattr(config_model.gaze, 'behavior_mnt_dir') and beh_path:
                beh_path = beh_path.replace("/raw/", config_model.gaze.behavior_mnt_dir)
            
            export_gaze_data(
                cfg, 
                output_dir,
                config_model.session.stim_path,
                beh_path,
                config_model.session.beh_offset
            )
            logger.info("Gaze data export completed successfully.")
        except Exception as e:
            logger.error(f"Failed to export gaze data: {e}")

    # Export screen data if requested
    if hasattr(config_model.session, 'export_screen') and config_model.session.export_screen:
        logger.info("Exporting screen data...")
        try:
            # Construct full stimulus path
            stim_path = config_model.session.stim_path
            if stim_path:
                stim_path = f'/mnt/stor01/{stim_path}/FreeViewingVideoExperimentSynched.mat'
            
            export_screen_data(cfg, output_dir, stim_path)
            logger.info("Screen data export completed successfully.")
        except Exception as e:
            logger.error(f"Failed to export screen data: {e}")

    logger.info(f"Export completed successfully. Data saved to: {output_dir}")
    logger.info("Summary: See log directory for detailed export information.")


if __name__ == "__main__":
    main()