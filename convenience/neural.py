"""Convenience functions for neural data access."""

import logging
import sys
from pathlib import Path
from typing import Optional

# Add the project root to the path so we can import schema
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from scripts.modules.neural_utils import (
    extract_probe_id,
    get_probe_parameters,
    load_spike_data,
    normalize_spike_times,
    organize_spikes_by_unit,
)

logger = logging.getLogger(__name__)


def get_neural_data(session_start_time: int, electrode_id: str, db_modules: Optional[tuple] = None) -> pd.DataFrame:
    """
    Get neural data for a specific session and electrode.
    
    Args:
        session_start_time: The session start time
        electrode_id: The electrode ID
        db_modules: Optional database modules (acq, ephys, stim)
        
    Returns:
        DataFrame with columns:
        - unit_id: The unit identifier
        - spike_times_ms: Spike times in milliseconds
        - unit_type: The unit type (e.g., 'good', 'mua', 'noise')
        - experiment_start_time: Start time of the experiment in milliseconds
        - experiment_end_time: End time of the experiment in milliseconds
    """
    # Find spike path for the electrode
    # This is a simplified approach - in a real implementation, you might need to search for the correct path
    spike_path = f"/path/to/spike_data/{session_start_time}/{electrode_id}/03_sorting/sorter_output"
    
    # In a real implementation, you would need to determine the actual spike path
    # For now, we'll assume it's provided or can be constructed
    
    try:
        # Load spike data
        spike_times, spike_clusters, cluster_labels = load_spike_data(spike_path)
        
        # Get probe parameters
        probe_fs, ephys_offset, ephys_slope = get_probe_parameters(
            db_modules, session_start_time, extract_probe_id(spike_path)
        )
        
        # Normalize spike times to milliseconds
        spike_times_norm_ms, _ = normalize_spike_times(spike_times, probe_fs, ephys_offset, ephys_slope)
        
        # Organize spikes by unit
        spike_times_by_unit_ms, _ = organize_spikes_by_unit(spike_times_norm_ms, spike_times, spike_clusters)
        
        # Get experiment start and end times
        experiment_start_time = 0.0  # Start time is typically 0
        experiment_end_time = float(np.ceil(spike_times_norm_ms.max())) + 1000  # Add 1 second buffer
        
        # Create dataframe
        data = []
        for unit_id, times in spike_times_by_unit_ms.items():
            # Get unit type from cluster_labels
            unit_type = cluster_labels[cluster_labels['cluster_id'] == unit_id]['KSLabel'].iloc[0] \
                if not cluster_labels[cluster_labels['cluster_id'] == unit_id].empty else 'unknown'
            
            data.append({
                'unit_id': unit_id,
                'spike_times_ms': times,
                'unit_type': unit_type,
                'experiment_start_time': experiment_start_time,
                'experiment_end_time': experiment_end_time
            })
        
        return pd.DataFrame(data)
    
    except Exception as e:
        logger.error(f"Error loading neural data for session {session_start_time}, electrode {electrode_id}: {e}")
        raise