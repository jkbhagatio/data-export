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

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf, open_dict
from pydantic import ValidationError

# Add the project root to the path so we can import schema and modules
sys.path.append(str(Path(__file__).parent.parent.parent))

# Import our utility modules
from data_export.scripts.modules.gaze_utils import (
    export_gaze_data,
    find_behavior_path_with_tolerance,
)
from data_export.scripts.modules.neural_utils import (
    check_export_success,
    export_neural_data,
    find_path_with_timestamp_tolerance,
    is_auto_discovery_mode,
    is_export_already_complete,
    setup_database,
    setup_logging,
    validate_config_with_pydantic,
    validate_session_config,
)
from data_export.scripts.modules.screen_utils import export_screen_data

# Set up logging
logger = logging.getLogger(__name__)


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, tuple) and any(
                isinstance(x, np.integer) or isinstance(x, np.floating) for x in obj
        ):
            return tuple(
                int(x)
                if isinstance(x, np.integer)
                else float(x)
                if isinstance(x, np.floating)
                else x
                for x in obj
            )
        return super().default(obj)


def auto_discover_session_info_default(cfg: DictConfig, db_modules: tuple) -> DictConfig:
    """
    Auto-discover session information from database using session_start_time and electrode_id.
    This is the default discovery method for standard sessions.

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
    restrictions = cfg.session.database_restrictions or {}

    logger.info(
        f"Auto-discovering session information for session_start_time: {session_start_time}, electrode_id: {electrode_id}"
    )

    base_query = (
            acq.Sessions
            * acq.Ephys
            * acq.MultiNPTimeToTimestamps
            * acq.Stimulation
            * acq.BehaviorTraces
    )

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
        session_info["beh_offset"] = (
                sessions[0]["beh_start_time"] - sessions[0]["session_start_time"]
        )
        logger.info(f"Calculated behavior offset: {session_info['beh_offset']}")
    else:
        session_info["beh_offset"] = 0
        logger.info("No behavior offset found, using 0")

    # Determine animal name from subject_id
    animal_map = cfg.session.subject_to_animal or {"35": "Malachi", "37": "Goliath"}
    subject_id = session_info["subject_id"]
    animal = animal_map.get(
        str(subject_id), f"Subject_{subject_id}"
    )

    # Build spike path for single electrode export with fuzzy timestamp matching
    session = sessions[0]  # We're only exporting single electrode
    session_path = session["session_path"]
    ephys_time = session_path.split("/")[-1]
    probe = f"probe_{session['slot_id']}_{session['port_id']}"

    # Use fuzzy matching for spike path with configurable tolerance
    tolerance_seconds = cfg.session.timestamp_tolerance_seconds if hasattr(cfg.session, "timestamp_tolerance_seconds") else 1
    tolerance_minutes = cfg.session.timestamp_tolerance_minutes if hasattr(cfg.session, "timestamp_tolerance_minutes") else 0
    spike_path_template = "/mnt/stor02/enigma/pipeline_output/{animal}/FreeViewingVideoExperiment/{ephys_time}/spike_sorting/{probe}/03_sorting/sorter_output"
    base_template = spike_path_template.format(
        animal=animal, probe=probe, ephys_time="{ephys_time}"
    )

    spike_path = find_path_with_timestamp_tolerance(base_template, ephys_time, tolerance_seconds, tolerance_minutes)
    session_info["spike_path"] = spike_path
    logger.info(f"Discovered spike path: {spike_path}")

    # Set default values for optional fields
    session_info["train_tier"] = getattr(cfg.session, "train_tier", None)
    session_info["test_tier"] = getattr(cfg.session, "test_tier", None)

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


def auto_discover_session_info_GLX(cfg: DictConfig, db_modules: tuple) -> DictConfig:
    """
    Auto-discover session information from database using session_start_time and electrode_id.
    This is the discovery method for SpikeGLX sessions.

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
    restrictions = cfg.session.database_restrictions or {}

    logger.info(
        f"Auto-discovering GLX session information for session_start_time: {session_start_time}, electrode_id: {electrode_id}"
    )

    base_query = (
            acq.EphysSpikeGLXSessions
            * acq.EphysSpikeGLXStream
            * acq.EphysSpikeGLX
            * acq.Stimulation
            * acq.BehaviorTraces
    )

    # Apply session_start_time restriction
    query = base_query & {"session_start_time": session_start_time, "stream_type": "ap"}

    # electrode restriction
    electrode = f"imec{electrode_id}.ap"  # e.g. "imec0.ap"
    query = query & {"stream_name": electrode}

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
        session_info["beh_offset"] = (
                sessions[0]["beh_start_time"] - sessions[0]["session_start_time"]
        )
        logger.info(f"Calculated behavior offset: {session_info['beh_offset']}")
    else:
        session_info["beh_offset"] = 0
        logger.info("No behavior offset found, using 0")

    # Determine animal name from subject_id
    animal_map = cfg.session.subject_to_animal or {"35": "Malachi", "37": "Goliath"}
    subject_id = session_info["subject_id"]
    animal = animal_map.get(
        str(subject_id), f"Subject_{subject_id}"
    )

    session = sessions[0]
    # Use stim path to determine time (since session_path no longer exists)
    ephys_time = stim_paths[0].split("/")[-1]
    print(ephys_time)
    probe = f"probe_imec{electrode_id}"  # e.g. "probe_imec0"

    # Use fuzzy matching for spike path with configurable tolerance
    tolerance_seconds = cfg.session.timestamp_tolerance_seconds if hasattr(cfg.session, "timestamp_tolerance_seconds") else 1
    tolerance_minutes = cfg.session.timestamp_tolerance_minutes if hasattr(cfg.session, "timestamp_tolerance_minutes") else 0
    spike_path_template = "/mnt/stor02/enigma/pipeline_output/{animal}/FreeViewingVideoExperiment/{ephys_time}/spike_sorting/{probe}/03_sorting/sorter_output"
    base_template = spike_path_template.format(
        animal=animal, probe=probe, ephys_time="{ephys_time}"
    )

    spike_path = find_path_with_timestamp_tolerance(base_template, ephys_time, tolerance_seconds, tolerance_minutes)
    session_info["spike_path"] = spike_path
    logger.info(f"Discovered spike path: {spike_path}")

    # Set default values for optional fields
    session_info["train_tier"] = getattr(cfg.session, "train_tier", None)
    session_info["test_tier"] = getattr(cfg.session, "test_tier", None)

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


def auto_discover_session_info(cfg: DictConfig, db_modules: tuple) -> DictConfig:
    """
    Auto-discover session information from database using session_start_time and electrode_id.
    Uses either the default discovery method or the SpikeGLX discovery method based on config.

    Args:
        cfg: Configuration with session_start_time and electrode_id
        db_modules: Database modules (acq, ephys, stim)

    Returns:
        Updated configuration with discovered session information
    """
    # Check if spikeGLX is specified in the config
    if hasattr(cfg.session, "spikeGLX") and cfg.session.spikeGLX:
        return auto_discover_session_info_GLX(cfg, db_modules)
    else:
        return auto_discover_session_info_default(cfg, db_modules)


@hydra.main(version_base=None, config_path="../../../configs", config_name="unified_export")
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

    # Check if export is already complete and can be skipped
    if is_export_already_complete(output_dir, cfg):
        logger.info(f"Export already completed for {output_dir_name} - skipping")
        return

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
                behavior_mnt_dirs = cfg.gaze.behavior_mnt_dir
                # If it's a string, convert to list for uniform handling
                if isinstance(behavior_mnt_dirs, str):
                    behavior_mnt_dirs = [behavior_mnt_dirs]

                # Try each mount directory with tolerance
                original_beh_path = beh_path
                found = False
                for mnt_dir in behavior_mnt_dirs:
                    beh_path = original_beh_path.replace("/raw/", mnt_dir)
                    # Apply fuzzy matching for behavior path timing discrepancies
                    if beh_path:
                        tolerance_seconds = cfg.session.timestamp_tolerance_seconds if hasattr(cfg.session,
                                                                                       "timestamp_tolerance_seconds") else 1
                        tolerance_minutes = cfg.session.timestamp_tolerance_minutes if hasattr(cfg.session,
                                                                                       "timestamp_tolerance_minutes") else 0
                        beh_path = find_behavior_path_with_tolerance(beh_path, tolerance_seconds, tolerance_minutes)
                        if os.path.exists(beh_path.replace("%d", "0")):
                            found = True
                            break

                # If none of the mount directories worked, try the original path with tolerance
                if not found and original_beh_path:
                    tolerance_seconds = cfg.session.timestamp_tolerance_seconds if hasattr(cfg.session,
                                                                                   "timestamp_tolerance_seconds") else 1
                    tolerance_minutes = cfg.session.timestamp_tolerance_minutes if hasattr(cfg.session,
                                                                                   "timestamp_tolerance_minutes") else 0
                    beh_path = find_behavior_path_with_tolerance(original_beh_path, tolerance_seconds, tolerance_minutes)

            export_gaze_data(
                cfg, output_dir, cfg.session.stim_path, beh_path, cfg.session.beh_offset
            )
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

    # Verify export success
    success, missing_items = check_export_success(output_dir, cfg)

    if success:
        logger.info(f"Export completed successfully. Data saved to: {output_dir}")

        # Make the exported folder accessible to all users
        try:
            os.chmod(output_dir, 0o777)
            logger.info(f"Successfully set permissions to 777 for {output_dir}")
        except Exception as e:
            logger.warning(f"Failed to set permissions for {output_dir}: {e}")

        logger.info("Summary: See log directory for detailed export information.")
        sys.exit(0)
    else:
        logger.error(f"Export completed with missing components: {', '.join(missing_items)}")
        logger.error(f"Export FAILED for {output_dir_name}")
        sys.exit(1)


if __name__ == "__main__":
    main()