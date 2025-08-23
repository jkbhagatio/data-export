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

# Import the unified auto-discovery functions
from data_export.scripts.export import (
    auto_discover_session_info_default,
    auto_discover_session_info_GLX,
    auto_discover_session_info
)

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
                        tolerance = cfg.session.timestamp_tolerance_seconds if hasattr(cfg.session, "timestamp_tolerance_seconds") else 1
                        beh_path = find_behavior_path_with_tolerance(beh_path, tolerance)
                        if os.path.exists(beh_path.replace("%d", "0")):
                            found = True
                            break
                
                # If none of the mount directories worked, try the original path with tolerance
                if not found and original_beh_path:
                    tolerance = cfg.session.timestamp_tolerance_seconds if hasattr(cfg.session, "timestamp_tolerance_seconds") else 1
                    beh_path = find_behavior_path_with_tolerance(original_beh_path, tolerance)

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
