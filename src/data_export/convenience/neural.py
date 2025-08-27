"""Convenience functions for neural data access."""

import logging
import os
import sys
from pathlib import Path

# Add the project root to the path so we can import schema
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd

from data_export.scripts.modules.neural_utils import (
    find_path_with_timestamp_tolerance,
    get_probe_parameters,
    load_spike_data,
    normalize_spike_times,
    organize_spikes_by_unit,
    extract_probe_id,
)

logger = logging.getLogger(__name__)


def discover_spike_path(session_start_time: int, electrode_id: int, db_modules: tuple | None = None, timestamp_tolerance_seconds: int = 5, timestamp_tolerance_minutes: int = 0) -> str:
    """
    Auto-discover spike path using database information or fallback to default structure.
    
    Args:
        session_start_time: The session start time
        electrode_id: The electrode ID (port_id)
        db_modules: Optional database modules (acq, ephys, stim)
        timestamp_tolerance_seconds: Tolerance in seconds for timestamp matching (default: 5)
        timestamp_tolerance_minutes: Tolerance in minutes for timestamp matching (default: 0)
        
    Returns:
        str: Path to spike sorting data
    """
    if db_modules is None:
        logger.warning("Database not available for auto-discovery - using default path structure")
        # Try to find a subject_id mapping or use a default
        subject_id = 35  # Default to Malachi
        animal = "Malachi"
        
        # Use default path structure with timestamp tolerance
        spike_path_template = "/mnt/stor02/enigma/pipeline_output/{animal}/FreeViewingVideoExperiment/{ephys_time}/spike_sorting/probe_1_{electrode_id}/03_sorting/sorter_output"
        base_template = spike_path_template.format(
            animal=animal, electrode_id=electrode_id, ephys_time="{ephys_time}"
        )
        
        # Try to find path with timestamp tolerance
        spike_path = find_path_with_timestamp_tolerance(base_template, str(session_start_time), timestamp_tolerance_seconds, timestamp_tolerance_minutes)
        return spike_path
    
    # If database is available, use the proper auto-discovery (matching main export script)
    acq, ephys, stim = db_modules
    
    try:
        # Query session information (matching auto_discover_session_info in export.py)
        base_query = (
            acq.Sessions
            * acq.Ephys
            * acq.MultiNPTimeToTimestamps
        )
        
        query = base_query & {"session_start_time": session_start_time, "port_id": electrode_id}
        sessions = query.fetch(as_dict=True)
        
        if not sessions:
            raise ValueError(f"No session found for session_start_time: {session_start_time} with electrode_id: {electrode_id}")
            
        session = sessions[0]
        subject_id = session["subject_id"]
        
        # Determine animal name from subject_id (using defaults from main export script)
        animal_map = {"35": "Malachi", "37": "Goliath"}
        animal = animal_map.get(str(subject_id), f"Subject_{subject_id}")
        
        # Get probe information
        probe = f"probe_{session['slot_id']}_{session['port_id']}"
        
        # Build spike path with timestamp tolerance (matching main export script)
        session_path = session["session_path"]
        ephys_time = session_path.split("/")[-1]
        
        spike_path_template = "/mnt/stor02/enigma/pipeline_output/{animal}/FreeViewingVideoExperiment/{ephys_time}/spike_sorting/{probe}/03_sorting/sorter_output"
        base_template = spike_path_template.format(
            animal=animal, probe=probe, ephys_time="{ephys_time}"
        )
        
        # Use fuzzy matching for spike path with configurable tolerance
        spike_path = find_path_with_timestamp_tolerance(base_template, ephys_time, timestamp_tolerance_seconds, timestamp_tolerance_minutes)
        
        logger.info(f"Auto-discovered spike path: {spike_path}")
        return spike_path
        
    except Exception as e:
        logger.error(f"Failed to auto-discover spike path: {e}")
        raise


def get_neural_data(
    session_start_time: int,
    electrode_id: int,
    db_modules: tuple | None = None,
    spike_path: str | None = None,
    timestamp_tolerance_seconds: int = 5,
) -> pd.DataFrame:
    """
    Get neural data for a specific session and electrode.

    Args:
        session_start_time: The session start time
        electrode_id: The electrode ID (port_id)
        db_modules: Optional database modules (acq, ephys, stim)
        spike_path: Optional explicit path to spike data
        timestamp_tolerance_seconds: Tolerance in seconds for timestamp matching (default: 5)
        timestamp_tolerance_minutes: Tolerance in minutes for timestamp matching (default: 0)

    Returns:
        DataFrame with columns:
        - unit_id: The unit identifier
        - spike_times_ms: Spike times in milliseconds (as list)
        - unit_type: The unit type (e.g., 'good', 'mua', 'noise')
        - experiment_start_time: Start time of the experiment in milliseconds
        - experiment_end_time: End time of the experiment in milliseconds
    """
    try:
        # If spike_path is not provided, auto-discover it
        if spike_path is None:
            spike_path = discover_spike_path(session_start_time, electrode_id, db_modules, timestamp_tolerance_seconds, timestamp_tolerance_minutes)
            logger.info(f"Auto-discovered spike path: {spike_path}")

        # Load spike data
        try:
            spike_times, spike_clusters, cluster_labels = load_spike_data(spike_path)
        except FileNotFoundError as e:
            logger.error(f"Spike data not found at path: {spike_path}")
            logger.error("This might be because:")
            logger.error("1. The session data doesn't exist")
            logger.error("2. The path auto-discovery failed")
            logger.error("3. The data is stored in a different location")
            raise FileNotFoundError(f"Could not find spike data at {spike_path}. {str(e)}")

        # Extract probe_id for parameter lookup
        probe_id = extract_probe_id(spike_path)
        
        # Get probe parameters (matching main export script)
        probe_fs, ephys_offset, ephys_slope = get_probe_parameters(
            db_modules, session_start_time, probe_id
        )

        # Normalize spike times to milliseconds (matching main export script)
        spike_times_norm_ms, _ = normalize_spike_times(
            spike_times, probe_fs, ephys_offset, ephys_slope
        )

        # Organize spikes by unit (matching main export script)
        spike_times_by_unit_ms, _ = organize_spikes_by_unit(
            spike_times_norm_ms, spike_times_norm_ms, spike_clusters
        )

        # Get experiment start and end times (matching main export script)
        experiment_start_time = 0.0  # Start time is typically 0
        experiment_end_time = (
            float(np.ceil(spike_times_norm_ms.max())) if len(spike_times_norm_ms) > 0 else 0.0
        )

        # Create dataframe (matching main export script)
        data = []
        for unit_id, times in spike_times_by_unit_ms.items():
            # Get unit type from cluster_labels
            unit_type_mask = cluster_labels["cluster_id"] == unit_id
            unit_type = "unknown"
            if not unit_type_mask.empty and unit_type_mask.any():
                unit_type = cluster_labels[unit_type_mask]["KSLabel"].iloc[0]

            data.append(
                {
                    "unit_id": unit_id,
                    "spike_times_ms": times.tolist(),  # Convert to list for JSON serialization
                    "unit_type": unit_type,
                    "experiment_start_time": experiment_start_time,
                    "experiment_end_time": experiment_end_time,
                }
            )

        return pd.DataFrame(data)

    except Exception as e:
        logger.error(
            f"Error loading neural data for session {session_start_time}, electrode {electrode_id}: {e}"
        )
        raise
