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
    apply_quality_criteria,
    bin_spikes_with_counts,
    bin_spikes_for_units,
    check_and_load_no_filtering_export,
    compute_temporal_features,
    create_export_report,
    ensure_spike_path_is_list,
    extract_probe_id,
    extract_slot_port_from_probe_id,
    get_probe_parameters,
    get_session_sampling_rates,
    is_auto_discovery_mode,
    is_no_filtering_config,
    load_spike_data,
    normalize_spike_times,
    omegaconf_to_dict,
    organize_spikes_by_unit,
    process_single_probe,
    save_export_data,
    save_no_filtering_export,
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
    Auto-discover session information from database using session_start_time.

    Args:
        cfg: Configuration with session_start_time and optional restrictions
        db_modules: Database modules (acq, ephys, stim)

    Returns:
        Updated configuration with discovered session information
    """
    if db_modules is None:
        raise ValueError("Database connection required for auto-discovery mode")

    acq, ephys, stim = db_modules

    # Get session_start_time and restrictions from config
    session_start_time = cfg.session.session_start_time
    restrictions = cfg.session.get("database_restrictions", {})

    logger.info(f"Auto-discovering session information for session_start_time: {session_start_time}")

    base_query = acq.Sessions * acq.Ephys * acq.MultiNPTimeToTimestamps * acq.Stimulation * acq.BehaviorTraces

    # Apply session_start_time restriction
    query = base_query & {"session_start_time": session_start_time}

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
        raise ValueError(f"No sessions found for session_start_time {session_start_time} with given restrictions")

    logger.info(f"Found {len(sessions)} session record(s)")

    # Process session information
    session_info = {
        "session_start_time": session_start_time,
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

    # Determine animal name from subject_id
    animal_map = cfg.session.get("subject_to_animal", {"35": "Malachi", "37": "Goliath"})
    animal = animal_map.get(str(session_info["subject_id"]), f"Subject_{session_info['subject_id']}")

    # Build spike paths
    spike_paths = []
    for session in sessions:
        session_path = session["session_path"]
        ephys_time = session_path.split("/")[-1]
        probe = f"probe_{session['slot_id']}_{session['port_id']}"

        spike_path = f"/mnt/stor02/enigma/pipeline_output/{animal}/FreeViewingVideoExperiment/{ephys_time}/spike_sorting/{probe}/03_sorting/sorter_output"
        spike_paths.append(spike_path)

        logger.info(f"Discovered spike path: {spike_path}")

    # Set spike_path as single string or list depending on number of probes
    # Even with auto_discovery, we're now limiting to a single electrode
    if len(spike_paths) >= 1:
        session_info["spike_path"] = spike_paths[0]  # Always take the first probe for single electrode export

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

    logger.info(f"Auto-discovery completed for {animal} session with 1 probe (single electrode mode)")
    return updated_cfg


@hydra.main(version_base=None, config_path="../configs", config_name="goliath_unified_export")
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
    spike_paths = ensure_spike_path_is_list(config_model.session.spike_path)
    port_id = extract_slot_port_from_probe_id(extract_probe_id(spike_paths[0]))[1] if spike_paths else 1  # Default to port 1 if not found
    output_dir_name = f"{subject_id}_{session_start_time}_{port_id}"
    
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

    # Check if we can load pre-computed metrics from no_filtering export
    pre_computed_summary = check_and_load_no_filtering_export(output_dir, cfg)

    # Determine if we need to compute all metrics (for no_filtering export or if pre-computed not available)
    need_full_computation = pre_computed_summary is None

    # Check if current config is no_filtering (all criteria disabled)
    is_no_filtering = is_no_filtering_config(cfg)

    if is_no_filtering and not need_full_computation:
        logger.info("Current config is no_filtering and no_filtering export already exists - skipping duplicate export")
        return

    response_path = output_dir / f"responses_{config_model.export.target_sampling_rate}Hz"
    if config_model.export.export_suffix:
        response_path = response_path.with_name(f"{response_path.name}_{config_model.export.export_suffix}")

    # Handle single spike path (single electrode)
    spike_paths = ensure_spike_path_is_list(config_model.session.spike_path)
    if len(spike_paths) > 1:
        logger.info(f"Multiple spike paths found. Processing only the first one for single electrode export: {spike_paths[0]}")
        spike_paths = [spike_paths[0]]
    logger.info(f"Processing probe: {extract_probe_id(spike_paths[0])}")

    # Get probe-specific sampling rates (and validate consistency)
    probe_sampling_rates = get_session_sampling_rates(db_modules, config_model.session.session_start_time, spike_paths)

    # Calculate recording duration
    probe_id = extract_probe_id(spike_paths[0])
    probe_fs, ephys_offset, ephys_slope = get_probe_parameters(db_modules, config_model.session.session_start_time, probe_id)
    spike_times_temp, _, _ = load_spike_data(spike_paths[0])
    spike_times_norm_ms_temp, _ = normalize_spike_times(spike_times_temp, probe_fs, ephys_offset, ephys_slope)
    total_duration_ms = int(np.ceil(spike_times_norm_ms_temp.max())) + 1000
    total_duration_s = total_duration_ms / 1000

    logger.info(f"Recording duration: {total_duration_s / 60:.1f} minutes")

    # Initialize cluster summary
    if pre_computed_summary is not None:
        logger.info("Using pre-computed metrics from no_filtering export")
        cluster_summary = pre_computed_summary.copy()

        # Reconstruct spike_times_by_unit_* from pre-computed data if needed
        if is_no_filtering:
            # For no_filtering configs, we don't need to recompute, just use pre-computed
            spike_times_by_unit_ms = {}
            spike_times_by_unit_samples = {}
        else:
            # For filtered configs, we need the spike times for binning later
            logger.info("Reconstructing spike times from probe for filtered export...")
            all_spike_times_ms = {}
            all_spike_times_samples = {}

            for spike_path in spike_paths:
                probe_id = extract_probe_id(spike_path)
                probe_fs, ephys_offset, ephys_slope = get_probe_parameters(
                    db_modules, config_model.session.session_start_time, probe_id
                )
                spike_times, spike_clusters, _ = load_spike_data(spike_path)
                spike_times_norm_ms, spike_times_norm_samples = normalize_spike_times(
                    spike_times, probe_fs, ephys_offset, ephys_slope
                )
                probe_spike_times_ms, probe_spike_times_samples = organize_spikes_by_unit(
                    spike_times_norm_ms, spike_times_norm_samples, spike_clusters
                )

                # Make unit IDs unique
                for old_unit_id, times_ms in probe_spike_times_ms.items():
                    new_unit_id = f"{probe_id}_{old_unit_id}"
                    all_spike_times_ms[new_unit_id] = times_ms

                for old_unit_id, times_samples in probe_spike_times_samples.items():
                    new_unit_id = f"{probe_id}_{old_unit_id}"
                    all_spike_times_samples[new_unit_id] = times_samples

            spike_times_by_unit_ms = all_spike_times_ms
            spike_times_by_unit_samples = all_spike_times_samples
    else:
        logger.info("Computing all metrics from scratch")

        # Process single probe
        cluster_summary_probe, spike_times_ms_probe, spike_times_samples_probe, probe_id, probe_fs = (
            process_single_probe(
                spike_paths[0],
                cfg,
                db_modules,
                total_duration_s,
            )
        )

        cluster_summary = cluster_summary_probe
        spike_times_by_unit_ms = spike_times_ms_probe
        spike_times_by_unit_samples = spike_times_samples_probe

        logger.info(f"Probe {probe_id}: processed {len(cluster_summary)} units")

        # Save no_filtering export with all computed metrics
        logger.info("Saving no_filtering export with all computed metrics...")

        # Bin all spikes for no_filtering export
        all_binned_spikes, all_adjusted_start_time = bin_spikes_for_units(
            cluster_summary["cluster_id"].values,
            spike_times_by_unit_samples,
            probe_fs,  # Use the probe_fs for the single electrode
            config_model.export.target_sampling_rate,
            total_duration_s,
            config_model.stability.enforce_refractory_period,
            "Binning all spikes for no_filtering",
        )

        # Save no_filtering export
        save_no_filtering_export(
            cluster_summary, all_binned_spikes, all_adjusted_start_time, output_dir, cfg, total_duration_ms
        )

    # Apply quality criteria to get valid units
    valid_units = apply_quality_criteria(cluster_summary, cfg)
    logger.info(f"Selected {len(valid_units)} valid units out of {len(cluster_summary)}")

    # Process spikes for export (only the valid units)
    logger.info("Binning spikes for export...")
    valid_unit_ids = cluster_summary.iloc[valid_units]["cluster_id"].values

    binned_spikes, adjusted_start_time = bin_spikes_for_units(
        valid_unit_ids,
        spike_times_by_unit_samples,
        probe_fs,  # Use the probe_fs for the single electrode
        config_model.export.target_sampling_rate,
        total_duration_s,
        config_model.stability.enforce_refractory_period,
        "Binning spikes for export",
    )

    logger.info(f"Binned spikes shape: {binned_spikes.shape}")
    logger.info(f"Sparsity: {np.mean(binned_spikes == 0):.3f}")

    # Save data
    save_export_data(
        binned_spikes, adjusted_start_time, response_path, cfg, total_duration_ms, cluster_summary.iloc[valid_units]
    )

    # Create export report (save in log directory, separate from data)
    if config_model.export.compute_report:
        logger.info("Creating comprehensive export report...")
        create_export_report(cluster_summary, valid_units, cfg, session_log_dir)
        logger.info(f"Report and logs saved to: {session_log_dir}")
    else:
        logger.info("Skipping export report generation (compute_report=False)")

    # Export gaze data if requested
    if hasattr(config_model.session, 'export_gaze') and config_model.session.export_gaze:
        logger.info("Exporting gaze data...")
        try:
            export_gaze_data(cfg, output_dir)
            logger.info("Gaze data export completed successfully.")
        except Exception as e:
            logger.error(f"Failed to export gaze data: {e}")

    # Export screen data if requested
    if hasattr(config_model.session, 'export_screen') and config_model.session.export_screen:
        logger.info("Exporting screen data...")
        try:
            export_screen_data(cfg, output_dir)
            logger.info("Screen data export completed successfully.")
        except Exception as e:
            logger.error(f"Failed to export screen data: {e}")

    logger.info(f"Export completed successfully. Data saved to: {response_path}")
    logger.info(f"Summary: Exported {len(valid_units)} units out of {len(cluster_summary)} total units")


if __name__ == "__main__":
    main()