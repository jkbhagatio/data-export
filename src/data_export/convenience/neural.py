"""Convenience functions for neural data access."""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add the project root to the path so we can import schema
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd

from data_export.scripts.modules.neural_utils import (
    extract_probe_id,
    get_probe_parameters,
    load_spike_data,
    normalize_spike_times,
    organize_spikes_by_unit,
)

logger = logging.getLogger(__name__)


def get_neural_data(
    session_start_time: int, 
    electrode_id: int, 
    db_modules: Optional[Tuple] = None,
    spike_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Get neural data for a specific session and electrode.
    
    Args:
        session_start_time: The session start time
        electrode_id: The electrode ID (port_id)
        db_modules: Optional database modules (acq, ephys, stim)
        spike_path: Optional explicit path to spike data
        
    Returns:
        DataFrame with columns:
        - unit_id: The unit identifier
        - spike_times_ms: Spike times in milliseconds (as list)
        - unit_type: The unit type (e.g., 'good', 'mua', 'noise')
        - experiment_start_time: Start time of the experiment in milliseconds
        - experiment_end_time: End time of the experiment in milliseconds
    """
    try:
        # If spike_path is not provided, we need to construct it
        # In a real implementation, this would be determined from database or config
        if spike_path is None:
            # This is a placeholder - in real implementation, you'd need to determine the path
            # based on the session_start_time and electrode_id
            spike_path = f"/path/to/spike_data/{session_start_time}/electrode_{electrode_id}/03_sorting/sorter_output"
            logger.warning(f"Using placeholder spike path: {spike_path}")
        
        # Load spike data
        spike_times, spike_clusters, cluster_labels = load_spike_data(spike_path)
        
        # Create a probe_id for single electrode
        probe_id = f"electrode_{electrode_id}"
        
        # Get probe parameters
        probe_fs, ephys_offset, ephys_slope = get_probe_parameters(
            db_modules, session_start_time, probe_id
        )
        
        # Normalize spike times to milliseconds
        spike_times_norm_ms, _ = normalize_spike_times(spike_times, probe_fs, ephys_offset, ephys_slope)
        
        # Organize spikes by unit
        spike_times_by_unit_ms, _ = organize_spikes_by_unit(spike_times_norm_ms, spike_times, spike_clusters)
        
        # Get experiment start and end times
        experiment_start_time = 0.0  # Start time is typically 0
        experiment_end_time = float(np.ceil(spike_times_norm_ms.max())) if len(spike_times_norm_ms) > 0 else 0.0
        
        # Create dataframe
        data = []
        for unit_id, times in spike_times_by_unit_ms.items():
            # Get unit type from cluster_labels
            unit_type_mask = cluster_labels['cluster_id'] == unit_id
            unit_type = 'unknown'
            if not unit_type_mask.empty and unit_type_mask.any():
                unit_type = cluster_labels[unit_type_mask]['KSLabel'].iloc[0]
            
            data.append({
                'unit_id': unit_id,
                'spike_times_ms': times.tolist(),  # Convert to list for JSON serialization
                'unit_type': unit_type,
                'experiment_start_time': experiment_start_time,
                'experiment_end_time': experiment_end_time
            })
        
        return pd.DataFrame(data)
    
    except Exception as e:
        logger.error(f"Error loading neural data for session {session_start_time}, electrode {electrode_id}: {e}")
        raise