#!/usr/bin/env python
"""
Neural Data Export Script
Exports neural spike data with configurable quality criteria and stimulus information.
"""

import logging
import pprint
import warnings
from typing import Dict, List, Optional, Tuple, Union

import hydra
import pandas as pd
import scipy

from gaze_analysis.stim import StimReader
from joblib import Parallel, delayed
from npyx.feat import temporal_features
from npyx.spk_t import enforce_rp, train_quality
from omegaconf import DictConfig, OmegaConf, open_dict
from pydantic import ValidationError
from scipy import stats

import cv2
import os
import datajoint as dj
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from pathlib import Path
from tqdm import tqdm
from copy import copy
from scipy import io
from scipy import stats
from scipy import signal
from sklearn.model_selection import train_test_split
import scipy
from pathlib import Path
from torchcodec.decoders import VideoDecoder

# Import our schema models
from schema.models import Config

# Set up logging
logger = logging.getLogger(__name__)


def omegaconf_to_dict(cfg: DictConfig) -> dict:
    """Convert OmegaConf config to a regular dictionary."""
    return OmegaConf.to_container(cfg, resolve=True)


def validate_config_with_pydantic(cfg: DictConfig) -> Config:
    """Validate configuration using Pydantic models."""
    config_dict = omegaconf_to_dict(cfg)
    return Config(**config_dict)


def extract_probe_id(spike_path: str) -> str:
    """Extract probe ID from spike path."""
    # Example: /path/to/probe_2_1/03_sorting/sorter_output -> probe_2_1
    path_parts = Path(spike_path).parts
    for part in path_parts:
        if part.startswith("probe_"):
            return part
    # Fallback - use the parent directory name if no probe_ prefix found
    return Path(spike_path).parent.parent.name


def extract_slot_port_from_probe_id(probe_id: str) -> Tuple[Optional[int], Optional[int]]:
    """Extract slot_id and port_id from probe ID."""
    # Example: probe_2_1 -> slot_id=2, port_id=1
    try:
        parts = probe_id.split("_")
        if len(parts) >= 3 and parts[0] == "probe":
            slot_id = int(parts[1])
            port_id = int(parts[2])
            return slot_id, port_id
    except (ValueError, IndexError):
        pass

    logger.warning(f"Could not extract slot_id/port_id from probe_id: {probe_id}")
    return None, None


def get_probe_parameters(
    db_modules: Optional[Tuple], session_start_time: int, probe_id: str
) -> Tuple[float, float, float]:
    """Get probe sampling rate and timing conversion parameters."""
    if db_modules is None:
        logger.warning("Database not available - using default parameters")
        return 30000.0, 0.0, 1.0  # fs, ephys_offset, ephys_slope

    acq, _, _ = db_modules
    slot_id, port_id = extract_slot_port_from_probe_id(probe_id)

    if slot_id is None or port_id is None:
        logger.warning(f"Could not extract probe identifiers for {probe_id} - using defaults")
        return 30000.0, 0.0, 1.0

    # Query probe-specific parameters
    restriction = dict(session_start_time=session_start_time, slot_id=slot_id, port_id=port_id)

    try:
        # Try MultiNPTimeToTimestamps first (newer table structure)
        try:
            result = (acq.MultiNPTimeToTimestamps() & restriction).fetch1()
            fs = result["fs"]
            ephys_offset = result["ephys_offset"]
            ephys_slope = result["ephys_slope"]
            return fs, ephys_offset, ephys_slope
        except AttributeError:
            # Fall back to NPTimeToTimestamps (older structure, likely single probe)
            result = (acq.NPTimeToTimestamps() & dict(session_start_time=session_start_time)).fetch1()
            fs = result["Fs"]  # Note: capital F in older table
            ephys_offset = result["ephys_offset"]
            ephys_slope = result["ephys_slope"]
            return fs, ephys_offset, ephys_slope
    except Exception as e:
        logger.warning(f"Failed to fetch probe-specific parameters for {probe_id}: {e}")
        logger.warning("Using default parameters")
        return 30000.0, 0.0, 1.0


def get_session_sampling_rates(
    db_modules: Optional[Tuple], session_start_time: int, spike_paths: List[str]
) -> Dict[str, float]:
    """Get sampling rates for all probes in a session."""
    probe_fs = {}

    for spike_path in spike_paths:
        probe_id = extract_probe_id(spike_path)
        fs, _, _ = get_probe_parameters(db_modules, session_start_time, probe_id)
        probe_fs[probe_id] = fs

    # Check if all probes have the same sampling rate
    unique_fs = set(probe_fs.values())
    if len(unique_fs) > 1:
        logger.warning(f"Different sampling rates detected across probes: {probe_fs}")
        # Raise an error if the values are more than 1% different from each other
        if max(unique_fs) / min(unique_fs) > 1.01:
            raise ValueError(
                "Sampling rates across probes are more than 1% different from each other. "
                "Please manually check whether something went wrong."
            )
    else:
        logger.info(f"All probes have consistent sampling rate: {list(unique_fs)[0]:.1f} Hz")

    return probe_fs


def normalize_spike_times(
    spike_times: np.ndarray, fs: float, ephys_offset: float, ephys_slope: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize spike times using probe-specific parameters."""
    spike_times_norm_ms = (((spike_times * 1000) / fs) * ephys_slope) + ephys_offset
    spike_times_norm_samples = (spike_times_norm_ms / 1000 * fs).astype(int)
    return spike_times_norm_ms, spike_times_norm_samples


def ensure_spike_path_is_list(spike_path: Union[str, List[str]]) -> List[str]:
    """Ensure spike_path is a list, converting single string if needed."""
    if isinstance(spike_path, str):
        return [spike_path]
    return spike_path


def make_unit_ids_unique_across_probes(
    spike_times_by_unit_ms: Dict, spike_times_by_unit_samples: Dict, probe_id: str
) -> Tuple[Dict, Dict]:
    """Make unit IDs unique by prefixing with probe ID."""
    updated_ms = {}
    updated_samples = {}

    for old_unit_id, times_ms in spike_times_by_unit_ms.items():
        new_unit_id = f"{probe_id}_{old_unit_id}"
        updated_ms[new_unit_id] = times_ms

    for old_unit_id, times_samples in spike_times_by_unit_samples.items():
        new_unit_id = f"{probe_id}_{old_unit_id}"
        updated_samples[new_unit_id] = times_samples

    return updated_ms, updated_samples


def process_single_probe(
    spike_path: str,
    cfg: DictConfig,
    db_modules: Optional[Tuple],
    trials: Optional[List],
    trial_types: Optional[np.ndarray],
    trial_valids: Optional[np.ndarray],
    total_duration_s: float,
) -> Tuple[pd.DataFrame, Dict, Dict, str, float]:
    """Process a single probe and return its data with unique unit IDs."""
    probe_id = extract_probe_id(spike_path)
    logger.info(f"Processing probe: {probe_id} from path: {spike_path}")

    # Get probe parameters
    probe_fs, ephys_offset, ephys_slope = get_probe_parameters(db_modules, cfg.session.session_start_time, probe_id)

    # Load spike data for this probe
    spike_times, spike_clusters, cluster_labels = load_spike_data(spike_path)

    # Normalize spike times using probe-specific parameters
    spike_times_norm_ms, spike_times_norm_samples = normalize_spike_times(
        spike_times, probe_fs, ephys_offset, ephys_slope
    )

    # Organize spikes by unit
    spike_times_by_unit_ms, spike_times_by_unit_samples = organize_spikes_by_unit(
        spike_times_norm_ms, spike_times_norm_samples, spike_clusters
    )

    # Make unit IDs unique across probes
    spike_times_by_unit_ms, spike_times_by_unit_samples = make_unit_ids_unique_across_probes(
        spike_times_by_unit_ms, spike_times_by_unit_samples, probe_id
    )

    # Add probe information to cluster labels and make unit IDs unique
    cluster_labels = cluster_labels.copy()
    cluster_labels["probe_id"] = probe_id
    cluster_labels["original_unit_id"] = cluster_labels["cluster_id"]
    cluster_labels["cluster_id"] = cluster_labels["cluster_id"].apply(lambda x: f"{probe_id}_{x}")

    # Compute stability metrics for this probe
    logger.info(f"Computing stability metrics for probe {probe_id}...")

    # Presence ratio - parallel computation
    def compute_presence_ratio_wrapper(unit_id):
        return compute_presence_ratio_for_unit(
            unit_id, spike_times_by_unit_samples, total_duration_s, probe_fs, cfg.stability.presence_ratio_bin_size_s
        )

    presence_ratios = Parallel(n_jobs=cfg.processing.n_jobs)(
        delayed(compute_presence_ratio_wrapper)(unit_id)
        for unit_id in tqdm(cluster_labels["cluster_id"], desc=f"Presence ratio ({probe_id})")
    )
    cluster_labels["presence_ratio"] = presence_ratios

    # Good spikes fraction - parallel computation (using original unit IDs for npyx)
    def compute_good_spikes_wrapper(original_unit_id):
        return compute_good_spikes_fraction(original_unit_id, spike_path, probe_fs, total_duration_s)

    good_spikes_fractions = Parallel(n_jobs=cfg.processing.n_jobs)(
        delayed(compute_good_spikes_wrapper)(original_unit_id)
        for original_unit_id in tqdm(cluster_labels["original_unit_id"], desc=f"Good spikes fraction ({probe_id})")
    )
    cluster_labels["good_spikes_fraction"] = good_spikes_fractions

    # Functional metrics - compute only if stimulus data is available
    if cfg.session.stim_path is not None and trials is not None:
        logger.info(f"Computing functional metrics for probe {probe_id}...")
        test_responses, test_trial_mapping = compute_test_responses(
            trials, trial_types, trial_valids, spike_times_by_unit_ms, cfg.session.test_tier
        )

        reliability_metrics = analyze_neural_reliability(test_responses)
        cluster_labels["variance_explained"] = reliability_metrics["variance_explained"]

        # Compute LOO slopes
        slopes = np.full(test_responses.shape[2], np.nan)
        for i in range(test_responses.shape[2]):
            if reliability_metrics["all_loo_correlations"][i].mean() > 0:
                coeffs, _ = fit_loo_correlations(reliability_metrics["all_loo_correlations"][i])
                slopes[i] = abs(coeffs[0])

        cluster_labels["loo_slope"] = slopes
    else:
        cluster_labels["variance_explained"] = np.nan
        cluster_labels["loo_slope"] = np.nan

    # Temporal features
    logger.info(f"Computing temporal features for probe {probe_id}...")
    # Need to map back to original unit IDs for temporal features computation
    original_spike_times = {}
    for new_unit_id, times in spike_times_by_unit_samples.items():
        original_unit_id = int(new_unit_id.split("_")[-1])  # Extract original ID
        original_spike_times[original_unit_id] = times

    temporal_features_df = compute_temporal_features(original_spike_times, cfg.processing.n_jobs)

    # Merge temporal features (mapping from original to new unit IDs)
    for idx, row in cluster_labels.iterrows():
        original_id = row["original_unit_id"]
        if original_id in temporal_features_df.index:
            temporal_row = temporal_features_df.loc[original_id]
            for col in temporal_features_df.columns:
                cluster_labels.loc[idx, col] = temporal_row[col]

    return cluster_labels, spike_times_by_unit_ms, spike_times_by_unit_samples, probe_id, probe_fs


class Trial:
    """Backwards compatibility trial class for stimulus reading."""

    def __init__(self, i: int, trial_info: Dict):
        self.trial_type = trial_info["trial_type"][i]
        self.timestamp = trial_info["swapTimes"][i]
        self.valid = trial_info["validTrial"][i]
        if self.trial_type.startswith("dynamic"):
            self.image_id = np.nan
            self.movie_id = trial_info["cond"][i]["file_name"]
        else:
            self.image_id = trial_info["image_idx_used"][i]
            self.movie_id = np.nan


def setup_database(cfg: DictConfig) -> Optional[Tuple]:
    """Set up database connection and modules using Pydantic model."""
    # Validate config with Pydantic model
    try:
        config_model = validate_config_with_pydantic(cfg)
        # Pretty print the validated config
        logger.info("Database configuration:")
        logger.info(pprint.pformat(config_model.database.model_dump(), indent=2, width=100))
    except ValidationError as e:
        logger.error(f"Configuration validation failed in setup_database: {e}")
        raise

    dj.config["database.host"] = config_model.database.host
    dj.config["database.user"] = config_model.database.user
    dj.config["database.password"] = config_model.database.password

    schema_name = getattr(config_model.database, "schema_name", "acq")

    acq = dj.create_virtual_module(schema_name, schema_name)
    ephys = dj.create_virtual_module("ephys", "ephys")
    stim = dj.create_virtual_module("stimulation", "stimulation")

    return acq, ephys, stim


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
    if len(spike_paths) == 1:
        session_info["spike_path"] = spike_paths[0]
    else:
        session_info["spike_path"] = spike_paths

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

    logger.info(f"Auto-discovery completed for {animal} session with {len(spike_paths)} probe(s)")
    return updated_cfg


def is_auto_discovery_mode(cfg: DictConfig) -> bool:
    """Check if configuration is set up for auto-discovery mode using Pydantic model."""
    try:
        config_model = validate_config_with_pydantic(cfg)
        # Check if session has auto_discover attribute and if it's True
        # We use getattr with a default of False in case the field doesn't exist
        return getattr(config_model.session, "auto_discover", False)
    except ValidationError:
        # If validation fails, we can't determine if it's auto-discovery mode
        return False


def validate_session_config(cfg: DictConfig) -> None:
    """Validate that session configuration has all required fields using Pydantic model."""
    # Pydantic model already validates required fields, so we just need to log the information
    config_model = validate_config_with_pydantic(cfg)
    
    # Log configuration summary
    logger.info(f"Session configuration validated: {config_model.session.name}")
    logger.info(f"  Session start time: {config_model.session.session_start_time}")
    logger.info(f"  Subject ID: {config_model.session.subject_id}")
    logger.info(f"  Spike path(s): {config_model.session.spike_path}")
    logger.info(f"  Stimulus path: {config_model.session.stim_path}")


def load_stimulus_data(stim_path: str) -> Tuple[object, Dict, float]:
    """Load and process stimulus data."""
    if StimReader is None:
        raise ImportError("gaze_analysis not available - cannot load stimulus data")

    sr = StimReader(stim_path)
    stim = scipy.io.loadmat(stim_path, struct_as_record=False, squeeze_me=True)
    stimParams = stim["stim"]

    monitor_width = stimParams.params.constants.monitorCenter[0] * 2
    monitor_distance = stimParams.params.constants.monitorDistance
    monitor_size = stimParams.params.constants.monitorSize[0]

    # Calculate pixels per degree
    pixel_per_deg = 1 / (np.degrees(np.arctan(monitor_size / (2 * monitor_distance))) * 2 / monitor_width)

    return sr, stimParams, pixel_per_deg


def load_and_process_trials(sr: object) -> Tuple[List[Trial], np.ndarray, np.ndarray]:
    """Load and process trial information."""
    trials = [Trial(i, sr.trial_info) for i in range(len(sr.trial_info["validTrial"]))]
    trial_valids = np.hstack([i.valid for i in trials])
    trial_types = np.hstack([i.trial_type for i in trials])

    return trials, trial_valids, trial_types


def load_spike_data(spike_path: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load spike data from kilosort output."""
    spike_times = np.load(spike_path + "/spike_times.npy")
    spike_clusters = np.load(spike_path + "/spike_clusters.npy")
    cluster_labels = pd.read_csv(spike_path + "/cluster_KSlabel.tsv", sep="\t")

    return spike_times, spike_clusters, cluster_labels


def organize_spikes_by_unit(
    spike_times_norm_ms: np.ndarray, spike_times_norm_samples: np.ndarray, spike_clusters: np.ndarray
) -> Tuple[Dict, Dict]:
    """Organize spike times by unit ID."""
    spike_times_by_unit_ms = {}
    spike_times_by_unit_samples = {}

    unique_clusters = np.unique(spike_clusters)
    for cluster_id in unique_clusters:
        cluster_mask = spike_clusters == cluster_id
        spike_times_by_unit_ms[cluster_id] = spike_times_norm_ms[cluster_mask]
        spike_times_by_unit_samples[cluster_id] = spike_times_norm_samples[cluster_mask]

    return spike_times_by_unit_ms, spike_times_by_unit_samples


def compute_presence_ratio(
    spike_times_samples: np.ndarray, recording_duration_s: float, bin_size_s: float, fs: float
) -> float:
    """Compute the fraction of time bins containing at least one spike."""
    recording_duration_samples = int(recording_duration_s * fs)
    bin_size_samples = int(bin_size_s * fs)
    n_bins = int(np.ceil(recording_duration_samples / bin_size_samples))
    bin_edges = np.linspace(0, recording_duration_samples, n_bins + 1)
    spike_counts, _ = np.histogram(spike_times_samples, bins=bin_edges)
    bins_with_spikes = np.sum(spike_counts > 0)

    return float(bins_with_spikes / n_bins)


def compute_presence_ratio_for_unit(
    unit_id: int, spike_times_by_unit_samples: Dict, total_duration_s: float, fs: float, bin_size_s: float = 60
) -> float:
    """Wrapper for computing presence ratio for a single unit."""
    return compute_presence_ratio(spike_times_by_unit_samples[unit_id], total_duration_s, bin_size_s, fs)


def compute_good_spikes_fraction(
    unit_id: int, spike_path: str, fs: float = 30000, recording_duration_s: float = 120
) -> float:
    """Compute good spikes fraction using npyx train_quality."""
    if train_quality is None:
        logger.warning("npyx not available - returning default good spikes fraction")
        return 1.0

    good_spikes_m, _, _ = train_quality(
        spike_path, unit_id, fs=fs, plot_debug=False, period_m=[0, recording_duration_s]
    )
    return good_spikes_m.mean()


def analyze_neural_reliability(data):
    """
    Analyze reliability of neural responses, storing all individual leave-one-out correlations.

    Parameters:
    data: numpy array of shape (n_repeats, n_images, n_neurons)

    Returns:
    dict containing reliability metrics and quality control info
    """
    n_repeats, n_images, n_neurons = data.shape

    variance_explained = np.zeros(n_neurons)
    mean_loo_correlations = np.zeros(n_neurons)
    all_loo_correlations = np.full((n_neurons, n_repeats), np.nan)  # Store all individual correlations
    fraction_responsive_repeats = np.zeros(n_neurons)

    for neuron in range(n_neurons):
        responses = data[:, :, neuron]

        # Count repeats with non-zero variance
        responsive_repeats = np.sum(responses.var(axis=1) > 0) / n_repeats
        fraction_responsive_repeats[neuron] = responsive_repeats

        # Variance explained calculation (using only responsive repeats)
        responsive_mask = responses.var(axis=1) > 0
        if np.sum(responsive_mask) > 1:
            responsive_data = responses[responsive_mask]
            total_var = responsive_data.var()
            noise_var = responsive_data.var(axis=0).mean()
            signal_var = total_var - noise_var
            variance_explained[neuron] = signal_var / total_var if total_var > 0 else 0

        # Leave-one-out correlation (only for responsive repeats)
        for i in range(n_repeats):
            if responses.var(axis=1)[i] > 0:  # Only include if current repeat is responsive
                other_repeats = np.delete(responses, i, axis=0)
                other_repeats_mask = other_repeats.var(axis=1) > 0
                if np.sum(other_repeats_mask) > 0:
                    other_repeats_mean = other_repeats[other_repeats_mask].mean(axis=0)
                    if np.var(other_repeats_mean) > 0:
                        corr, _ = stats.pearsonr(other_repeats_mean, responses[i])
                        all_loo_correlations[neuron, i] = corr

        # Calculate mean correlation for each neuron (ignoring nans)
        mean_loo_correlations[neuron] = np.nanmean(all_loo_correlations[neuron])

    return {
        "variance_explained": variance_explained,
        "mean_loo_correlations": mean_loo_correlations,
        "all_loo_correlations": all_loo_correlations,  # Shape: (n_neurons, n_repeats)
        "fraction_responsive_repeats": fraction_responsive_repeats,
    }


def fit_loo_correlations(correlations: np.ndarray) -> Tuple[np.ndarray, object]:
    """Fit a line to leave-one-out correlations."""
    valid_mask = ~np.isnan(correlations)
    x = np.arange(len(correlations))[valid_mask]
    y = correlations[valid_mask]

    coeffs = np.polyfit(x, y, deg=1)
    line = np.poly1d(coeffs)

    return coeffs, line


def compute_test_responses(
    trials: List[Trial],
    trial_types: np.ndarray,
    trial_valids: np.ndarray,
    spike_times_by_unit_ms: Dict,
    test_tier: str,
    n_imgs: int = 15,
    offset: int = 40,
    readout: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute test responses for functional analysis."""
    test_indices = np.where((trial_types == test_tier) & (trial_valids == 1))[0]

    # Get unique test sequences
    test_image_ids = [trials[i].image_id.flatten() for i in test_indices]
    test_image_ids = np.array(test_image_ids)
    unique_sequences, idx_map = np.unique(test_image_ids, axis=0, return_inverse=True)
    test_trial_mapping = idx_map

    # Compute responses
    unique_values = np.unique(test_trial_mapping)
    trial_count = 20
    test_responses = np.zeros((trial_count, len(unique_values) * n_imgs, len(spike_times_by_unit_ms)))

    for i in unique_values:
        current_trials = test_indices[np.where(test_trial_mapping == i)]
        for t in range(trial_count):
            for img in range(n_imgs):
                trial_start = int(np.round(trials[current_trials[t]].timestamp[2 + img])) + offset
                trial_end = trial_start + readout
                for u in range(len(spike_times_by_unit_ms)):
                    unit_spikes = list(spike_times_by_unit_ms.values())[u]
                    current_count = np.where((unit_spikes > trial_start) & (unit_spikes < trial_end))[0].shape[0]
                    test_responses[t, (i * n_imgs) + img, u] = current_count

    return test_responses, test_trial_mapping


def bin_spikes_with_counts(
    spike_samples: np.ndarray,
    original_fs: float,
    target_fs: float,
    duration: Optional[float] = None,
    enforce_refractory_period: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin spike times and return spike counts per bin."""
    if enforce_refractory_period and enforce_rp is not None:
        spike_samples = enforce_rp(spike_samples, enforced_rp=1, fs=original_fs)

    spike_times = np.array(spike_samples) / original_fs

    if duration is None:
        duration = float(np.max(spike_times)) if len(spike_times) > 0 else 1.0

    n_bins = int(np.ceil(duration * target_fs))
    bin_edges = np.linspace(0, duration, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    spike_counts, _ = np.histogram(spike_times, bins=bin_edges)

    return spike_counts, bin_edges, bin_centers


def apply_quality_criteria(cluster_summary: pd.DataFrame, cfg: DictConfig) -> np.ndarray:
    """Apply quality criteria to select valid units using Pydantic model."""
    # Validate config with Pydantic model
    try:
        config_model = validate_config_with_pydantic(cfg)
    except ValidationError as e:
        logger.error(f"Configuration validation failed in apply_quality_criteria: {e}")
        raise

    # Build mask progressively based on enabled criteria
    mask = np.ones(len(cluster_summary), dtype=bool)
    criteria_used = []

    # Stability criteria
    if config_model.export.use_stability_criteria:
        stability_mask = (cluster_summary["presence_ratio"] > config_model.export.quality_thresholds.presence_ratio) & (
            cluster_summary["good_spikes_fraction"] > config_model.export.quality_thresholds.good_spikes_fraction
        )
        mask &= stability_mask
        criteria_used.append("stability")

    # Functional criteria - only apply if stimulus data is available
    if config_model.export.use_functional_criteria:
        if config_model.session.stim_path is not None:
            functional_mask = (
                cluster_summary["variance_explained"] > config_model.export.quality_thresholds.variance_explained
            ) & (cluster_summary["loo_slope"] < config_model.export.quality_thresholds.loo_slope)
            mask &= functional_mask
            criteria_used.append("functional")
        else:
            logger.warning(
                "Functional criteria requested but no stimulus data available - skipping functional filtering"
            )
            logger.warning("Consider setting use_functional_criteria: false in your config")

    # Temporal criteria
    if config_model.export.use_regularity_criteria:
        # Calculate LvR percentile threshold
        lvr_threshold = cluster_summary["LvR"].quantile(config_model.export.quality_thresholds.lvr_percentile)
        temporal_mask = cluster_summary["LvR"] >= lvr_threshold
        mask &= temporal_mask
        criteria_used.append("regularity")

    if not criteria_used:
        warnings.warn("No quality filtering criteria selected", stacklevel=2)

    logger.info(f"Applied {', '.join(criteria_used)} criteria")
    return np.where(mask)[0]


def save_export_data(
    binned_spikes: np.ndarray,
    bin_centers: np.ndarray,
    response_path: Path,
    cfg: DictConfig,
    total_duration_ms: float,
    summary_df: pd.DataFrame,
) -> None:
    """Save the exported neural data using Pydantic model."""
    # Validate config with Pydantic model
    try:
        config_model = validate_config_with_pydantic(cfg)
    except ValidationError as e:
        logger.error(f"Configuration validation failed in save_export_data: {e}")
        raise
        
    response_path.mkdir(exist_ok=True, parents=True)

    save_dtype = getattr(config_model.export, "save_dtype", binned_spikes.dtype)

    # Create metadata
    response_meta = {
        "dtype": save_dtype,
        "start_time": bin_centers[0].item(),
        "is_mem_mapped": True,
        "modality": "sequence",
        "n_signals": binned_spikes.shape[0],
        "n_timestamps": binned_spikes.shape[1],
        "phase_shift_per_signal": False,
        "sampling_rate": config_model.export.target_sampling_rate,
        "end_time": total_duration_ms / 1000 + bin_centers[0].item(),
    }

    # experanto expects the data to be in the shape (n_timestamps, n_signals). Also, cast to save dtype.
    binned_spikes = binned_spikes.T.astype(save_dtype)

    assert binned_spikes.shape[0] > binned_spikes.shape[1], (
        "n_timestamps must be greater than n_signals. Something is wrong with the data."
    )

    # Save metadata
    with open(response_path / "meta.yml", "w") as outfile:
        yaml.dump(response_meta, outfile)

    # Save summary statistics
    meta_path = response_path / "meta"
    meta_path.mkdir(exist_ok=True, parents=True)

    np.save(meta_path / "means.npy", binned_spikes.mean(0))
    np.save(meta_path / "stds.npy", binned_spikes.std(0))

    # Save unit summary statistics and descriptors
    summary_df.to_csv(meta_path / "unit_summary.csv", index=False)

    # Save data
    data_file = response_path / "data.mem"

    # Check available disk space before attempting to write
    required_size_gb = binned_spikes.nbytes / (1024**3)  # Size in GB
    free_space_gb = _get_free_disk_space(response_path) / (1024**3)

    logger.info(f"Data size: {required_size_gb:.2f} GB")

    if free_space_gb < required_size_gb * 1.1:  # 10% buffer
        raise OSError(
            f"Insufficient disk space. Required: {required_size_gb:.2f} GB, Available: {free_space_gb:.2f} GB"
        )

    # Save using chunked writing to prevent bus errors
    _save_array_chunked(binned_spikes, data_file)

    logger.info(f"Successfully saved data to {data_file}")


def _get_free_disk_space(path: Path) -> int:
    """Get available disk space in bytes."""
    import shutil

    return shutil.disk_usage(path).free


def _save_array_chunked(array: np.ndarray, filepath: Path, chunk_size_mb: int = 100) -> None:
    """
    Save large numpy array using chunked writing to prevent bus errors.

    Args:
        array: Array to save
        filepath: Path to save file
        chunk_size_mb: Size of each chunk in MB
    """
    # Calculate chunk size in array elements
    element_size = array.dtype.itemsize
    chunk_size_bytes = chunk_size_mb * 1024 * 1024
    chunk_size_elements = chunk_size_bytes // element_size

    # Calculate chunk size along first dimension
    chunk_rows = max(1, chunk_size_elements // array.shape[1])

    # Create memmap file
    fp = np.memmap(
        filename=filepath,
        shape=array.shape,
        dtype=array.dtype,
        mode="w+",
    )

    # Write in chunks
    n_chunks = (array.shape[0] + chunk_rows - 1) // chunk_rows  # Ceiling division

    for i in tqdm(range(n_chunks), desc="Writing data chunks"):
        start_idx = i * chunk_rows
        end_idx = min((i + 1) * chunk_rows, array.shape[0])

        # Copy chunk to memmap
        fp[start_idx:end_idx] = array[start_idx:end_idx]

        # Flush to disk after each chunk
        fp.flush()

    # Final flush and cleanup
    fp.flush()
    del fp  # Explicitly delete to ensure file is closed


def compute_temporal_features(spike_times_by_unit_samples: Dict, n_jobs: int = 1) -> pd.DataFrame:
    """Compute temporal features for all units using npyx with parallel processing."""

    features_names = [
        "mfr",
        "mifr",
        "med_isi",
        "mode_isi",
        "prct5ISI",
        "entropy",
        "CV2_mean",
        "CV2_median",
        "CV",
        "IR",
        "Lv",
        "LvR",
        "LcV",
        "SI",
        "SKW",
        "std_isi",
        "burst_idx",
        "acg_burst_vs_mfr",
        "acg_oscill_vs_mfr",
    ]

    # Wrapper function for parallel processing
    def compute_temporal_features_for_unit(unit_id_times_tuple):
        unit_id, times = unit_id_times_tuple
        temp_features = temporal_features(times)
        return unit_id, temp_features

    # Parallel computation
    unit_items = list(spike_times_by_unit_samples.items())
    results = Parallel(n_jobs=n_jobs)(
        delayed(compute_temporal_features_for_unit)(item)
        for item in tqdm(unit_items, desc="Computing temporal features")
    )

    # Build dataframe from results
    features_df = pd.DataFrame(columns=features_names)
    for unit_id, temp_features in results:
        temp_df = pd.DataFrame({k: v for k, v in zip(features_names, temp_features)}, index=[unit_id])
        features_df = pd.concat([features_df, temp_df])

    return features_df


def create_export_report(
    cluster_summary: pd.DataFrame, valid_units: np.ndarray, cfg: DictConfig, output_dir: Path
) -> None:
    """Create a detailed report of the export process with comparison to previous methods using Pydantic model."""
    import datetime

    # Validate config with Pydantic model
    try:
        config_model = validate_config_with_pydantic(cfg)
    except ValidationError as e:
        logger.error(f"Configuration validation failed in create_export_report: {e}")
        raise

    # Create comparison with previous functional-only approach (only if functional metrics available)
    if config_model.session.stim_path is not None:
        functional_only_units = np.where(
            (cluster_summary["variance_explained"] > 0.15) & (cluster_summary["loo_slope"] < 0.005)
        )[0]
    else:
        functional_only_units = np.array([])
        logger.info("Skipping functional-only comparison (no stimulus data available)")

    stability_only_units = np.where(
        (cluster_summary["presence_ratio"] > config_model.export.quality_thresholds.presence_ratio)
        & (cluster_summary["good_spikes_fraction"] > config_model.export.quality_thresholds.good_spikes_fraction)
    )[0]

    # Create cross-tabulation analysis
    current_valid = np.isin(np.arange(len(cluster_summary)), valid_units)
    functional_valid = np.isin(np.arange(len(cluster_summary)), functional_only_units)
    stability_valid = np.isin(np.arange(len(cluster_summary)), stability_only_units)

    # Cross-tabulation matrix
    cross_tab = pd.crosstab(
        pd.Series(functional_valid, name="Functional_Valid"),
        pd.Series(stability_valid, name="Stability_Valid"),
        margins=True,
    )

    current_vs_functional = pd.crosstab(
        pd.Series(current_valid, name="Current_Method"),
        pd.Series(functional_valid, name="Previous_Functional"),
        margins=True,
    )

    # Detailed statistics
    report_data = {
        "export_timestamp": datetime.datetime.now().isoformat(),
        "session_info": {
            "name": config_model.session.name,
            "session_start_time": config_model.session.session_start_time,
            "subject_id": config_model.session.subject_id,
            "spike_path": config_model.session.spike_path,
            "stim_path": config_model.session.stim_path,
        },
        "export_config": omegaconf_to_dict(cfg),
        "unit_counts": {
            "total_units": len(cluster_summary),
            "current_exported": len(valid_units),
            "functional_only_method": len(functional_only_units) if config_model.session.stim_path is not None else "N/A",
            "stability_only_method": len(stability_only_units),
        },
        "unit_breakdown_by_label": cluster_summary.groupby("KSLabel").size().to_dict(),
        "exported_breakdown_by_label": cluster_summary.iloc[valid_units].groupby("KSLabel").size().to_dict(),
        "method_comparison": {
            "units_lost_vs_functional": len(functional_only_units) - len(valid_units)
            if config_model.session.stim_path is not None
            else "N/A",
            "units_gained_vs_functional": len(valid_units) - len(functional_only_units)
            if config_model.session.stim_path is not None
            else "N/A",
            "overlap_with_functional": len(np.intersect1d(valid_units, functional_only_units))
            if config_model.session.stim_path is not None
            else "N/A",
            "overlap_with_stability": len(np.intersect1d(valid_units, stability_only_units)),
            "functional_only_exclusive": len(np.setdiff1d(functional_only_units, valid_units))
            if config_model.session.stim_path is not None
            else "N/A",
            "current_method_exclusive": len(np.setdiff1d(valid_units, functional_only_units))
            if config_model.session.stim_path is not None
            else "N/A",
        },
        "quality_thresholds": {
            "presence_ratio": config_model.export.quality_thresholds.presence_ratio,
            "good_spikes_fraction": config_model.export.quality_thresholds.good_spikes_fraction,
            "variance_explained": config_model.export.quality_thresholds.variance_explained,
            "loo_slope": config_model.export.quality_thresholds.loo_slope,
        },
        "criteria_used": {
            "stability": config_model.export.use_stability_criteria,
            "functional": config_model.export.use_functional_criteria,
        },
        "quality_statistics": {
            "presence_ratio": {
                "mean": float(cluster_summary["presence_ratio"].mean()),
                "std": float(cluster_summary["presence_ratio"].std()),
                "min": float(cluster_summary["presence_ratio"].min()),
                "max": float(cluster_summary["presence_ratio"].max()),
                "median": float(cluster_summary["presence_ratio"].median()),
            },
            "good_spikes_fraction": {
                "mean": float(cluster_summary["good_spikes_fraction"].mean()),
                "std": float(cluster_summary["good_spikes_fraction"].std()),
                "min": float(cluster_summary["good_spikes_fraction"].min()),
                "max": float(cluster_summary["good_spikes_fraction"].max()),
                "median": float(cluster_summary["good_spikes_fraction"].median()),
            },
            "variance_explained": {
                "mean": float(cluster_summary["variance_explained"].mean())
                if config_model.session.stim_path is not None
                else "N/A",
                "std": float(cluster_summary["variance_explained"].std())
                if config_model.session.stim_path is not None
                else "N/A",
                "min": float(cluster_summary["variance_explained"].min())
                if config_model.session.stim_path is not None
                else "N/A",
                "max": float(cluster_summary["variance_explained"].max())
                if config_model.session.stim_path is not None
                else "N/A",
                "median": float(cluster_summary["variance_explained"].median())
                if config_model.session.stim_path is not None
                else "N/A",
            },
            "loo_slope": {
                "mean": float(np.nanmean(cluster_summary["loo_slope"])) if config_model.session.stim_path is not None else "N/A",
                "std": float(np.nanstd(cluster_summary["loo_slope"])) if config_model.session.stim_path is not None else "N/A",
                "min": float(np.nanmin(cluster_summary["loo_slope"])) if config_model.session.stim_path is not None else "N/A",
                "max": float(np.nanmax(cluster_summary["loo_slope"])) if config_model.session.stim_path is not None else "N/A",
                "median": float(np.nanmedian(cluster_summary["loo_slope"]))
                if config_model.session.stim_path is not None
                else "N/A",
            },
        },
    }

    # Save detailed data files
    cluster_summary.to_csv(output_dir / "cluster_summary_full.csv", index=False)
    cluster_summary.iloc[valid_units].to_csv(output_dir / "cluster_summary_exported.csv", index=False)
    cluster_summary.iloc[stability_only_units].to_csv(output_dir / "cluster_summary_stability_only.csv", index=False)

    # Save cross-tabulation tables
    if config_model.session.stim_path is not None and config_model.export.use_functional_criteria:
        cross_tab.to_csv(output_dir / "functional_vs_stability_crosstab.csv")
        current_vs_functional.to_csv(output_dir / "current_vs_functional_crosstab.csv")
        cluster_summary.iloc[functional_only_units].to_csv(
            output_dir / "cluster_summary_functional_only.csv", index=False
        )

    # Save comprehensive report
    try:
        with open(output_dir / "export_report.yaml", "w") as f:
            yaml.dump(report_data, f, default_flow_style=False)
    except Exception as e:
        logger.warning(f"Failed to save export report: {e}")

    # Create a summary text report for easy reading
    # Build functional metrics section based on availability
    if config_model.session.stim_path is not None:
        functional_section = f"""
Units that would be exported (functional-only): {report_data["unit_counts"]["functional_only_method"]}

Method Comparison:
-----------------
Units lost vs functional-only method: {report_data["method_comparison"]["units_lost_vs_functional"]}
Units gained vs functional-only method: {report_data["method_comparison"]["units_gained_vs_functional"]}
Overlap with functional-only method: {report_data["method_comparison"]["overlap_with_functional"]}
Functional-only exclusive units: {report_data["method_comparison"]["functional_only_exclusive"]}
Current method exclusive units: {report_data["method_comparison"]["current_method_exclusive"]}

Thresholds:
- Presence ratio: {config_model.export.quality_thresholds.presence_ratio}
- Good spikes fraction: {config_model.export.quality_thresholds.good_spikes_fraction}
- Variance explained: {config_model.export.quality_thresholds.variance_explained}
- LOO slope: {config_model.export.quality_thresholds.loo_slope}"""
    else:
        functional_section = f"""
Units that would be exported (functional-only): N/A (no stimulus data)

Method Comparison:
-----------------
Functional metrics not available (no stimulus data)

Thresholds:
- Presence ratio: {config_model.export.quality_thresholds.presence_ratio}
- Good spikes fraction: {config_model.export.quality_thresholds.good_spikes_fraction}
- Variance explained: N/A (no stimulus data)
- LOO slope: N/A (no stimulus data)"""

    summary_text = f"""
Neural Data Export Summary Report
===============================

Export Date: {report_data["export_timestamp"]}
Session: {config_model.session.name}
Session Start Time: {config_model.session.session_start_time}

Unit Counts:
-----------
Total units in session: {report_data["unit_counts"]["total_units"]}
Units exported (current method): {report_data["unit_counts"]["current_exported"]}
Units that would be exported (stability-only): {report_data["unit_counts"]["stability_only_method"]}{functional_section}

Quality Criteria Used:
---------------------
Stability criteria: {config_model.export.use_stability_criteria}
Functional criteria: {config_model.export.use_functional_criteria}

Unit Breakdown by KiloSort Label:
--------------------------------
{cluster_summary.groupby("KSLabel").size().to_string()}

Exported Units by KiloSort Label:
--------------------------------
{cluster_summary.iloc[valid_units].groupby("KSLabel").size().to_string()}
"""

    with open(output_dir / "export_summary.txt", "w") as f:
        f.write(summary_text)

    logger.info(f"Comprehensive export report saved to {output_dir}")


def check_and_load_no_filtering_export(output_dir: Path, cfg: DictConfig) -> Optional[pd.DataFrame]:
    """
    Check if a no_filtering export exists and load the pre-computed metrics.
    For multi-probe sessions, this checks for and loads data from all probes.

    Returns:
        DataFrame with all computed metrics if no_filtering export exists, None otherwise
    """
    # Validate config with Pydantic model
    try:
        config_model = validate_config_with_pydantic(cfg)
    except ValidationError as e:
        logger.error(f"Configuration validation failed in check_and_load_no_filtering_export: {e}")
        raise
    
    spike_paths = ensure_spike_path_is_list(config_model.session.spike_path)

    # For single probe, use the original logic
    if len(spike_paths) == 1:
        no_filtering_path = output_dir / f"responses_{config_model.export.target_sampling_rate}Hz_no_filtering"
        meta_path = no_filtering_path / "meta"
        summary_file = meta_path / "unit_summary.csv"

        if summary_file.exists():
            logger.info(f"Found existing no_filtering export at {no_filtering_path}")
            logger.info("Loading pre-computed metrics from no_filtering export...")

            # Load the summary data
            cluster_summary = pd.read_csv(summary_file)

            # Verify we have all the expected columns
            expected_columns = [
                "cluster_id",
                "KSLabel",
                "presence_ratio",
                "good_spikes_fraction",
            ]

            # Add functional columns only if stimulus data is available
            if config_model.session.stim_path is not None:
                expected_columns.extend(["variance_explained", "loo_slope"])

            # Add temporal features columns if they exist
            temporal_columns = [
                "mfr",
                "mifr",
                "med_isi",
                "mode_isi",
                "prct5ISI",
                "entropy",
                "CV2_mean",
                "CV2_median",
                "CV",
                "IR",
                "Lv",
                "LvR",
                "LcV",
                "SI",
                "SKW",
                "std_isi",
                "burst_idx",
                "acg_burst_vs_mfr",
                "acg_oscill_vs_mfr",
            ]
            expected_columns.extend(temporal_columns)

            missing_columns = [col for col in expected_columns if col not in cluster_summary.columns]
            if missing_columns:
                logger.warning(f"Missing columns in no_filtering export: {missing_columns}")
                logger.warning("Will recompute metrics from scratch")
                return None

            logger.info(f"Successfully loaded pre-computed metrics for {len(cluster_summary)} units")
            return cluster_summary
        else:
            logger.info("No existing no_filtering export found - will compute all metrics from scratch")
            return None

    # For multi-probe sessions, check if concatenated export exists
    else:
        no_filtering_path = output_dir / f"responses_{config_model.export.target_sampling_rate}Hz_no_filtering"
        meta_path = no_filtering_path / "meta"
        summary_file = meta_path / "unit_summary.csv"

        if summary_file.exists():
            logger.info(f"Found existing multi-probe no_filtering export at {no_filtering_path}")
            logger.info("Loading pre-computed metrics from multi-probe no_filtering export...")

            # Load the summary data
            cluster_summary = pd.read_csv(summary_file)

            # Verify we have all the expected columns including probe_id and original_unit_id
            expected_columns = [
                "cluster_id",
                "KSLabel",
                "probe_id",
                "original_unit_id",
                "presence_ratio",
                "good_spikes_fraction",
            ]

            # Add functional columns only if stimulus data is available
            if config_model.session.stim_path is not None:
                expected_columns.extend(["variance_explained", "loo_slope"])

            # Add temporal features columns if they exist
            temporal_columns = [
                "mfr",
                "mifr",
                "med_isi",
                "mode_isi",
                "prct5ISI",
                "entropy",
                "CV2_mean",
                "CV2_median",
                "CV",
                "IR",
                "Lv",
                "LvR",
                "LcV",
                "SI",
                "SKW",
                "std_isi",
                "burst_idx",
                "acg_burst_vs_mfr",
                "acg_oscill_vs_mfr",
            ]
            expected_columns.extend(temporal_columns)

            missing_columns = [col for col in expected_columns if col not in cluster_summary.columns]
            if missing_columns:
                logger.warning(f"Missing columns in multi-probe no_filtering export: {missing_columns}")
                logger.warning("Will recompute metrics from scratch")
                return None

            # Verify we have data from all expected probes
            expected_probe_ids = {extract_probe_id(spike_path) for spike_path in spike_paths}
            found_probe_ids = set(cluster_summary["probe_id"].unique())

            if expected_probe_ids != found_probe_ids:
                logger.warning(f"Expected probes {expected_probe_ids}, found {found_probe_ids}")
                logger.warning("Will recompute metrics from scratch")
                return None

            logger.info(
                f"Successfully loaded pre-computed metrics for {len(cluster_summary)} units across {len(found_probe_ids)} probes"
            )
            return cluster_summary
        else:
            logger.info("No existing multi-probe no_filtering export found - will compute all metrics from scratch")
            return None


def is_no_filtering_config(cfg: DictConfig) -> bool:
    """Check if the current configuration represents a no_filtering export using Pydantic model."""
    try:
        config_model = validate_config_with_pydantic(cfg)
        return (
            not config_model.export.use_functional_criteria
            and not config_model.export.use_stability_criteria
            and not config_model.export.use_regularity_criteria
        )
    except ValidationError:
        # If validation fails, we assume it's not a no_filtering config
        return False


def bin_spikes_for_units(
    unit_ids: np.ndarray,
    spike_times_by_unit_samples: Dict,
    fs: float,
    target_sampling_rate: float,
    total_duration_s: float,
    enforce_refractory_period: bool,
    description: str = "Binning spikes",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bin spikes for a set of units.

    Args:
        unit_ids: Array of unit IDs to bin
        spike_times_by_unit_samples: Dictionary mapping unit IDs to spike times
        fs: Sampling rate
        target_sampling_rate: Target sampling rate for binning
        total_duration_s: Total recording duration in seconds
        enforce_refractory_period: Whether to enforce refractory period
        description: Description for progress bar

    Returns:
        Tuple of (binned_spikes, bin_centers)
    """
    binned_spikes = []
    bin_centers = []

    for unit_id in tqdm(unit_ids, desc=description):
        spike_indices = spike_times_by_unit_samples[unit_id]
        spike_counts, bin_edges, b_centers = bin_spikes_with_counts(
            spike_indices,
            fs,
            target_sampling_rate,
            duration=total_duration_s,
            enforce_refractory_period=enforce_refractory_period,
        )
        binned_spikes.append(spike_counts)
        bin_centers.append(b_centers)

    binned_spikes = np.stack(binned_spikes)
    bin_centers = np.stack(bin_centers)

    # Verify bin centers are consistent
    assert np.allclose(bin_centers[0], bin_centers), "All rows in bin_centers should be identical"
    adjusted_start_time = bin_centers[0]

    return binned_spikes, adjusted_start_time


def save_no_filtering_export(
    cluster_summary: pd.DataFrame,
    binned_spikes: np.ndarray,
    bin_centers: np.ndarray,
    output_dir: Path,
    cfg: DictConfig,
    total_duration_ms: float,
) -> None:
    """Save the no_filtering export with all computed metrics using Pydantic model."""
    # Validate config with Pydantic model
    try:
        config_model = validate_config_with_pydantic(cfg)
    except ValidationError as e:
        logger.error(f"Configuration validation failed in save_no_filtering_export: {e}")
        raise
        
    no_filtering_path = output_dir / f"responses_{config_model.export.target_sampling_rate}Hz_no_filtering"

    logger.info(f"Saving no_filtering export to {no_filtering_path}")

    # Save the data
    save_export_data(binned_spikes, bin_centers, no_filtering_path, cfg, total_duration_ms, cluster_summary)

    logger.info("No_filtering export saved successfully")


def setup_logging(log_dir: Path, session_name: str) -> None:
    """Set up comprehensive logging to file and console."""
    log_dir.mkdir(exist_ok=True, parents=True)

    # Create formatters
    detailed_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s"
    )
    simple_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    # Set up file handlers
    detailed_handler = logging.FileHandler(log_dir / f"export_detailed_{session_name}.log")
    detailed_handler.setLevel(logging.DEBUG)
    detailed_handler.setFormatter(detailed_formatter)

    summary_handler = logging.FileHandler(log_dir / f"export_summary_{session_name}.log")
    summary_handler.setLevel(logging.INFO)
    summary_handler.setFormatter(simple_formatter)

    # Set up console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    # Clear any existing handlers
    root_logger.handlers.clear()

    # Add our handlers
    root_logger.addHandler(detailed_handler)
    root_logger.addHandler(summary_handler)
    root_logger.addHandler(console_handler)

    logger.info(f"Logging initialized for session: {session_name}")
    logger.info(f"Detailed logs: {detailed_handler.baseFilename}")
    logger.info(f"Summary logs: {summary_handler.baseFilename}")


@hydra.main(version_base=None, config_path="../configs", config_name="malachi_multiprobe_export_example")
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
        logger.info(pprint.pformat(config_model.model_dump(), indent=2, width=100))
    except ValidationError as e:
        logger.error(f"Configuration validation failed: {e}")
        raise

    db_modules = setup_database(cfg)

    if is_auto_discovery_mode(cfg):
        logger.info("Querying database for session information")
        cfg = auto_discover_session_info(cfg, db_modules)

    # Validate session configuration using Pydantic model
    # The Pydantic model already validates required fields, so we can skip the manual validation
    # but we'll keep the logging part
    logger.info(f"Session configuration validated: {config_model.session.name}")
    logger.info(f"  Session start time: {config_model.session.session_start_time}")
    logger.info(f"  Subject ID: {config_model.session.subject_id}")
    logger.info(f"  Spike path(s): {config_model.session.spike_path}")
    logger.info(f"  Stimulus path: {config_model.session.stim_path}")

    # Set up output directories
    # Save export data and logs in separate locations
    output_dir = Path(config_model.export.output_base_dir) / f"{config_model.session.session_start_time}_{config_model.export.suffix}"
    output_dir.mkdir(exist_ok=True, parents=True)

    # Create separate log directory in a different location
    log_base_dir = Path(config_model.export.output_base_dir).parent / "export_logs"
    session_log_dir = (
        log_base_dir / f"{config_model.session.session_start_time}_{config_model.export.suffix}" / str(config_model.export.export_suffix)
    )
    session_log_dir.mkdir(exist_ok=True, parents=True)

    # Set up comprehensive logging
    session_name = f"{config_model.session.session_start_time}"
    setup_logging(session_log_dir, session_name)

    logger.info(f"Starting neural data export with config: {config_model.session.name}")
    logger.info(f"Export data will be saved to: {output_dir}")
    logger.info(f"Logs and reports will be saved to: {session_log_dir}")

    # Validate configuration constraints using Pydantic model
    if config_model.export.compute_report and not config_model.export.use_stability_criteria:
        raise ValueError(
            "compute_report=True requires use_stability_criteria=True. "
            "Stability metrics are needed for comprehensive reporting but are expensive to compute. "
            "Set use_stability_criteria=True or compute_report=False."
        )

    # Validate functional criteria availability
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

    # Load stimulus data
    if config_model.session.stim_path is not None and config_model.export.use_functional_criteria:
        sr, stimParams, pixel_per_deg = load_stimulus_data(config_model.session.stim_path)
        trials, trial_valids, trial_types = load_and_process_trials(sr)
        logger.info(f"Loaded {len(trials)} trials, {np.sum(trial_valids)} valid")
    else:
        trials = None
        trial_valids = None
        trial_types = None

    # Handle multiple spike paths (probes)
    spike_paths = ensure_spike_path_is_list(config_model.session.spike_path)
    logger.info(f"Processing {len(spike_paths)} probe(s): {[extract_probe_id(p) for p in spike_paths]}")

    # Get probe-specific sampling rates (and validate consistency)
    probe_sampling_rates = get_session_sampling_rates(db_modules, config_model.session.session_start_time, spike_paths)

    # Calculate recording duration (estimate from probes)
    # Use first probe's sampling rate for duration estimation (should be consistent across probes)
    representative_fs = list(probe_sampling_rates.values())[0] if probe_sampling_rates else config_model.export.default_fs

    if len(spike_paths) == 1:
        probe_id = extract_probe_id(spike_paths[0])
        probe_fs, ephys_offset, ephys_slope = get_probe_parameters(db_modules, config_model.session.session_start_time, probe_id)
        spike_times_temp, _, _ = load_spike_data(spike_paths[0])
        spike_times_norm_ms_temp, _ = normalize_spike_times(spike_times_temp, probe_fs, ephys_offset, ephys_slope)
        total_duration_ms = int(np.ceil(spike_times_norm_ms_temp.max())) + 1000
        total_duration_s = total_duration_ms / 1000
    else:
        # For multi-probe, estimate duration from all probes
        max_duration_ms = 0
        for spike_path in spike_paths:
            probe_id = extract_probe_id(spike_path)
            probe_fs, ephys_offset, ephys_slope = get_probe_parameters(
                db_modules, config_model.session.session_start_time, probe_id
            )
            spike_times_temp, _, _ = load_spike_data(spike_path)
            spike_times_norm_ms_temp, _ = normalize_spike_times(spike_times_temp, probe_fs, ephys_offset, ephys_slope)
            probe_duration_ms = int(np.ceil(spike_times_norm_ms_temp.max())) + 1000
            max_duration_ms = max(max_duration_ms, probe_duration_ms)
        total_duration_ms = max_duration_ms
        total_duration_s = total_duration_ms / 1000

    logger.info(f"Recording duration: {total_duration_s / 60:.1f} minutes")

    # Initialize cluster summary
    if pre_computed_summary is not None:
        logger.info("Using pre-computed metrics from no_filtering export")
        cluster_summary = pre_computed_summary.copy()

        # Reconstruct spike_times_by_unit_* from pre-computed data if needed
        # This is complex, so we'll recompute if we need to do further processing
        if is_no_filtering:
            # For no_filtering configs, we don't need to recompute, just use pre-computed
            spike_times_by_unit_ms = {}
            spike_times_by_unit_samples = {}
        else:
            # For filtered configs, we need the spike times for binning later
            logger.info("Reconstructing spike times from probes for filtered export...")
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

        # Process each probe individually and collect results
        all_cluster_summaries = []
        all_spike_times_ms = {}
        all_spike_times_samples = {}

        for spike_path in spike_paths:
            cluster_summary_probe, spike_times_ms_probe, spike_times_samples_probe, probe_id, probe_fs = (
                process_single_probe(
                    spike_path,
                    cfg,
                    db_modules,
                    trials if config_model.session.stim_path is not None else None,
                    trial_types if config_model.session.stim_path is not None else None,
                    trial_valids if config_model.session.stim_path is not None else None,
                    total_duration_s,
                )
            )

            all_cluster_summaries.append(cluster_summary_probe)
            all_spike_times_ms.update(spike_times_ms_probe)
            all_spike_times_samples.update(spike_times_samples_probe)

            logger.info(f"Probe {probe_id}: processed {len(cluster_summary_probe)} units")

        # Concatenate results from all probes
        cluster_summary = pd.concat(all_cluster_summaries, ignore_index=True)
        spike_times_by_unit_ms = all_spike_times_ms
        spike_times_by_unit_samples = all_spike_times_samples

        logger.info(f"Total across all probes: {len(cluster_summary)} units")

        # Save no_filtering export with all computed metrics
        logger.info("Saving no_filtering export with all computed metrics...")

        # Bin all spikes for no_filtering export
        all_binned_spikes, all_adjusted_start_time = bin_spikes_for_units(
            cluster_summary["cluster_id"].values,
            spike_times_by_unit_samples,
            representative_fs,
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
        representative_fs,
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

    logger.info(f"Export completed successfully. Data saved to: {response_path}")
    logger.info(f"Summary: Exported {len(valid_units)} units out of {len(cluster_summary)} total units")


if __name__ == "__main__":
    main()
