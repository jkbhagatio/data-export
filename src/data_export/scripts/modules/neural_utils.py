"""Utility functions for neural data export."""

import logging
import os
import shutil
import sys
import warnings
from pathlib import Path

# Add the project root to the path so we can import schema
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from npyx.feat import temporal_features
from npyx.spk_t import enforce_rp, train_quality
from omegaconf import DictConfig, OmegaConf
from pydantic import ValidationError
from tqdm import tqdm

from data_export.schema.models import Config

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
    from pathlib import Path

    path_parts = Path(spike_path).parts
    for part in path_parts:
        if part.startswith("probe_"):
            return part
    # Fallback - use the parent directory name if no probe prefix found
    return Path(spike_path).parent.parent.name


def check_export_success(output_dir: Path, cfg: DictConfig) -> tuple[bool, list[str]]:
    """
    Check if an export completed successfully by validating all expected folders and files exist.

    Args:
        output_dir: Path to the export output directory
        cfg: Configuration object containing export parameters

    Returns:
        Tuple of (success_bool, list_of_missing_items)
    """
    missing_items = []

    # Check neural data
    target_sampling_rate = cfg.export.target_sampling_rate
    export_suffix = cfg.export.export_suffix or ""

    neural_folder_name = f"responses_{target_sampling_rate}Hz"
    if export_suffix:
        neural_folder_name = f"{neural_folder_name}_{export_suffix}"

    neural_path = output_dir / neural_folder_name
    if not neural_path.exists():
        missing_items.append(f"Neural data folder: {neural_folder_name}")
    else:
        # Check essential neural files
        neural_files = ["data.mem", "meta.yml"]
        neural_meta_files = ["meta/means.npy", "meta/stds.npy", "meta/unit_summary.csv"]

        for file in neural_files:
            if not (neural_path / file).exists():
                missing_items.append(f"Neural file: {neural_folder_name}/{file}")

        for file in neural_meta_files:
            if not (neural_path / file).exists():
                missing_items.append(f"Neural meta file: {neural_folder_name}/{file}")

    # Check gaze data if requested
    if hasattr(cfg.session, "export_gaze") and cfg.session.export_gaze:
        gaze_path = output_dir / "eye_tracker"
        if not gaze_path.exists():
            missing_items.append("Gaze data folder: eye_tracker")
        else:
            # Check essential gaze files
            gaze_files = ["data.mem", "meta.yml"]
            gaze_meta_files = ["meta/means.npy", "meta/stds.npy"]

            for file in gaze_files:
                if not (gaze_path / file).exists():
                    missing_items.append(f"Gaze file: eye_tracker/{file}")

            for file in gaze_meta_files:
                if not (gaze_path / file).exists():
                    missing_items.append(f"Gaze meta file: eye_tracker/{file}")

    # Check screen data if requested
    if hasattr(cfg.session, "export_screen") and cfg.session.export_screen:
        screen_path = output_dir / "screen"
        if not screen_path.exists():
            missing_items.append("Screen data folder: screen")
        else:
            # Check essential screen files
            screen_files = ["meta.yml", "timestamps.npy"]
            screen_folders = ["meta", "data"]

            for file in screen_files:
                if not (screen_path / file).exists():
                    missing_items.append(f"Screen file: screen/{file}")

            for folder in screen_folders:
                folder_path = screen_path / folder
                if not folder_path.exists():
                    missing_items.append(f"Screen folder: screen/{folder}")
                elif not any(folder_path.iterdir()):  # Check if folder is empty
                    missing_items.append(f"Screen folder is empty: screen/{folder}")

    # Check meta.json file
    meta_file = output_dir / "meta.json"
    if not meta_file.exists():
        missing_items.append("Session metadata file: meta.json")

    success = len(missing_items) == 0
    return success, missing_items


def is_export_already_complete(output_dir: Path, cfg: DictConfig) -> bool:
    """
    Check if export is already complete and can be skipped.
    Only returns True if overwrite=False and export is successful.

    Args:
        output_dir: Path to the export output directory
        cfg: Configuration object containing export parameters

    Returns:
        True if export should be skipped, False if it should run
    """
    # Check if export already exists and is complete
    if cfg.export.overwrite:
        logger.info("Overwrite flag is enabled - will re-run export")
        return False

    # Check if export already exists and is complete
    success, missing_items = check_export_success(output_dir, cfg)

    if success:
        logger.info(f"Export already completed successfully at {output_dir} - skipping")
        return True
    elif missing_items:
        logger.info(
            f"Incomplete export found at {output_dir}, missing: {', '.join(missing_items)} - will re-run"
        )
        return False
    else:
        return False


def extract_slot_port_from_probe_id(probe_id: str) -> tuple[int | None, int | None]:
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
    db_modules: tuple | None, session_start_time: int, probe_id: str
) -> tuple[float, float, float]:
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
            result = (
                acq.NPTimeToTimestamps() & dict(session_start_time=session_start_time)
            ).fetch1()
            fs = result["Fs"]  # Note: capital F in older table
            ephys_offset = result["ephys_offset"]
            ephys_slope = result["ephys_slope"]
            return fs, ephys_offset, ephys_slope
    except Exception as e:
        logger.warning(f"Failed to fetch probe-specific parameters for {probe_id}: {e}")
        logger.warning("Using default parameters")
        return 30000.0, 0.0, 1.0


def get_session_sampling_rates(
    db_modules: tuple | None, session_start_time: int, spike_paths: list[str]
) -> dict[str, float]:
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
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize spike times using probe-specific parameters."""
    spike_times_norm_ms = (((spike_times * 1000) / fs) * ephys_slope) + ephys_offset
    spike_times_norm_samples = (spike_times_norm_ms / 1000 * fs).astype(int)
    return spike_times_norm_ms, spike_times_norm_samples


def ensure_spike_path_is_list(spike_path: str | list[str]) -> list[str]:
    """Ensure spike_path is a list, converting single string if needed."""
    if isinstance(spike_path, str):
        return [spike_path]
    return spike_path


def process_single_probe(
    spike_path: str,
    cfg: DictConfig,
    db_modules: tuple | None,
    total_duration_s: float,
) -> tuple[pd.DataFrame, dict, dict, str, float]:
    """Process a single probe and return its data."""
    probe_id = extract_probe_id(spike_path)
    logger.info(f"Processing probe: {probe_id} from path: {spike_path}")

    # Get probe parameters
    probe_fs, ephys_offset, ephys_slope = get_probe_parameters(
        db_modules, cfg.session.session_start_time, probe_id
    )

    # Load spike data for this probe
    spike_times, spike_clusters, cluster_labels = load_spike_data(spike_path)

    # Normalize spike times using probe-specific parameters
    spike_times_norm_ms, spike_times_norm_samples = normalize_spike_times(
        spike_times, probe_fs, ephys_offset, ephys_slope
    )

    # Organize spikes by unit
    spike_times_by_unit_ms_orig, spike_times_by_unit_samples_orig = organize_spikes_by_unit(
        spike_times_norm_ms, spike_times_norm_samples, spike_clusters
    )

    # Add probe information to cluster labels
    cluster_labels = cluster_labels.copy()
    cluster_labels["probe_id"] = probe_id
    cluster_labels["original_unit_id"] = cluster_labels["cluster_id"]
    cluster_labels["cluster_id"] = cluster_labels["cluster_id"].apply(lambda x: f"{probe_id}_{x}")

    # Create new dictionaries with updated unit IDs to match cluster_labels
    spike_times_by_unit_ms = {
        f"{probe_id}_{unit_id}": times for unit_id, times in spike_times_by_unit_ms_orig.items()
    }
    spike_times_by_unit_samples = {
        f"{probe_id}_{unit_id}": times
        for unit_id, times in spike_times_by_unit_samples_orig.items()
    }

    # Compute stability metrics for this probe
    logger.info(f"Computing stability metrics for probe {probe_id}...")

    # Presence ratio - parallel computation
    def compute_presence_ratio_wrapper(unit_id):
        return compute_presence_ratio_for_unit(
            unit_id,
            spike_times_by_unit_samples,
            total_duration_s,
            probe_fs,
            cfg.stability.presence_ratio_bin_size_s,
        )

    presence_ratios = Parallel(n_jobs=cfg.processing.n_jobs)(
        delayed(compute_presence_ratio_wrapper)(unit_id)
        for unit_id in tqdm(cluster_labels["cluster_id"], desc=f"Presence ratio ({probe_id})")
    )
    cluster_labels["presence_ratio"] = presence_ratios

    # Good spikes fraction - parallel computation (using original unit IDs for npyx)
    def compute_good_spikes_wrapper(original_unit_id):
        return compute_good_spikes_fraction(
            original_unit_id, spike_path, probe_fs, total_duration_s
        )

    good_spikes_fractions = Parallel(n_jobs=cfg.processing.n_jobs)(
        delayed(compute_good_spikes_wrapper)(original_unit_id)
        for original_unit_id in tqdm(
            cluster_labels["original_unit_id"], desc=f"Good spikes fraction ({probe_id})"
        )
    )
    cluster_labels["good_spikes_fraction"] = good_spikes_fractions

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


def load_spike_data(spike_path: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load spike data from kilosort output."""
    spike_times = np.load(spike_path + "/spike_times.npy")
    spike_clusters = np.load(spike_path + "/spike_clusters.npy")
    cluster_labels = pd.read_csv(spike_path + "/cluster_KSlabel.tsv", sep="\t")

    return spike_times, spike_clusters, cluster_labels


def organize_spikes_by_unit(
    spike_times_norm_ms: np.ndarray,
    spike_times_norm_samples: np.ndarray,
    spike_clusters: np.ndarray,
) -> tuple[dict, dict]:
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
    unit_id: int,
    spike_times_by_unit_samples: dict,
    total_duration_s: float,
    fs: float,
    bin_size_s: float = 60,
) -> float:
    """Wrapper for computing presence ratio for a single unit."""
    return compute_presence_ratio(
        spike_times_by_unit_samples[unit_id], total_duration_s, bin_size_s, fs
    )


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


def compute_temporal_features(spike_times_by_unit_samples: dict, n_jobs: int = 1) -> pd.DataFrame:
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
        try:
            temp_features = temporal_features(times)
            return unit_id, temp_features
        except Exception as e:
            logger.error(f"Error computing temporal features for unit {unit_id}: {str(e)}")
            return unit_id, [np.nan] * len(features_names)

    # Parallel computation
    unit_items = list(spike_times_by_unit_samples.items())
    results = Parallel(n_jobs=n_jobs)(
        delayed(compute_temporal_features_for_unit)(item)
        for item in tqdm(unit_items, desc="Computing temporal features")
    )

    # Build dataframe from results
    features_df = pd.DataFrame(columns=features_names)
    for unit_id, temp_features in results:
        temp_df = pd.DataFrame(
            {k: v for k, v in zip(features_names, temp_features, strict=False)}, index=[unit_id]
        )
        features_df = pd.concat([features_df, temp_df])

    return features_df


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
        stability_mask = (
            cluster_summary["presence_ratio"]
            > config_model.export.quality_thresholds.presence_ratio
        ) & (
            cluster_summary["good_spikes_fraction"]
            > config_model.export.quality_thresholds.good_spikes_fraction
        )
        mask &= stability_mask
        criteria_used.append("stability")

    # Temporal criteria
    if config_model.export.use_regularity_criteria:
        # Calculate LvR percentile threshold
        lvr_threshold = cluster_summary["LvR"].quantile(
            config_model.export.quality_thresholds.lvr_percentile
        )
        temporal_mask = cluster_summary["LvR"] >= lvr_threshold
        mask &= temporal_mask
        criteria_used.append("regularity")

    if not criteria_used:
        warnings.warn("No quality filtering criteria selected", stacklevel=2)

    logger.info(f"Applied {', '.join(criteria_used)} criteria")
    return np.where(mask)[0]


def bin_spikes_with_counts(
    spike_samples: np.ndarray,
    original_fs: float,
    target_fs: float,
    duration: float | None = None,
    enforce_refractory_period: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def bin_spikes_for_units(
    unit_ids: np.ndarray,
    spike_times_by_unit_samples: dict,
    fs: float,
    target_sampling_rate: float,
    total_duration_s: float,
    enforce_refractory_period: bool,
    description: str = "Binning spikes",
) -> tuple[np.ndarray, np.ndarray]:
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


def save_export_data(
    binned_spikes: np.ndarray,
    bin_centers: np.ndarray,
    response_path,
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

    from pathlib import Path

    response_path = Path(response_path)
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
        import yaml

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
    free_space_gb = shutil.disk_usage(response_path).free / (1024**3)

    logger.info(f"Data size: {required_size_gb:.2f} GB")

    if free_space_gb < required_size_gb * 1.1:  # 10% buffer
        raise OSError(
            f"Insufficient disk space. Required: {required_size_gb:.2f} GB, Available: {free_space_gb:.2f} GB"
        )

    # Save using chunked writing to prevent bus errors
    _save_array_chunked(binned_spikes, data_file)

    logger.info(f"Successfully saved data to {data_file}")


def _save_array_chunked(array: np.ndarray, filepath, chunk_size_mb: int = 100) -> None:
    """
    Save large numpy array using chunked writing to prevent bus errors.

    Args:
        array: Array to save
        filepath: Path to save file
        chunk_size_mb: Size of each chunk in MB
    """
    from pathlib import Path

    filepath = Path(filepath)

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


def check_and_load_no_filtering_export(output_dir, cfg: DictConfig) -> pd.DataFrame | None:
    """
    Check if a no_filtering export exists and load the pre-computed metrics.

    Returns:
        DataFrame with all computed metrics if no_filtering export exists, None otherwise
    """
    # Validate config with Pydantic model
    try:
        config_model = validate_config_with_pydantic(cfg)
    except ValidationError as e:
        logger.error(f"Configuration validation failed in check_and_load_no_filtering_export: {e}")
        raise

    from pathlib import Path

    output_dir = Path(output_dir)
    spike_paths = ensure_spike_path_is_list(config_model.session.spike_path)

    # For single electrode, use the original logic
    no_filtering_path = (
        output_dir / f"responses_{config_model.export.target_sampling_rate}Hz_no_filtering"
    )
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
            "probe_id",
            "original_unit_id",
            "presence_ratio",
            "good_spikes_fraction",
        ]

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


def save_no_filtering_export(
    cluster_summary: pd.DataFrame,
    binned_spikes: np.ndarray,
    bin_centers: np.ndarray,
    output_dir,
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

    from pathlib import Path

    output_dir = Path(output_dir)
    no_filtering_path = (
        output_dir / f"responses_{config_model.export.target_sampling_rate}Hz_no_filtering"
    )

    logger.info(f"Saving no_filtering export to {no_filtering_path}")

    # Save the data
    save_export_data(
        binned_spikes, bin_centers, no_filtering_path, cfg, total_duration_ms, cluster_summary
    )

    logger.info("No_filtering export saved successfully")


def create_export_report(
    cluster_summary: pd.DataFrame, valid_units: np.ndarray, cfg: DictConfig, output_dir
) -> None:
    """Create a detailed report of the export process with comparison to previous methods using Pydantic model."""
    import datetime
    from pathlib import Path

    output_dir = Path(output_dir)

    # Validate config with Pydantic model
    try:
        config_model = validate_config_with_pydantic(cfg)
    except ValidationError as e:
        logger.error(f"Configuration validation failed in create_export_report: {e}")
        raise

    # Create comparison with previous functional-only approach (only if functional metrics available)
    functional_only_units = np.array([])
    logger.info(
        "Skipping functional-only comparison (no test responses in single electrode export)"
    )

    stability_only_units = np.where(
        (cluster_summary["presence_ratio"] > config_model.export.quality_thresholds.presence_ratio)
        & (
            cluster_summary["good_spikes_fraction"]
            > config_model.export.quality_thresholds.good_spikes_fraction
        )
    )[0]

    # Create cross-tabulation analysis
    current_valid = np.isin(np.arange(len(cluster_summary)), valid_units)
    stability_valid = np.isin(np.arange(len(cluster_summary)), stability_only_units)

    # Cross-tabulation matrix
    import pandas as pd

    cross_tab = pd.crosstab(
        pd.Series(current_valid, name="Current_Method"),
        pd.Series(stability_valid, name="Stability_Valid"),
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
            "stability_only_method": len(stability_only_units),
        },
        "unit_breakdown_by_label": cluster_summary.groupby("KSLabel").size().to_dict(),
        "exported_breakdown_by_label": cluster_summary.iloc[valid_units]
        .groupby("KSLabel")
        .size()
        .to_dict(),
        "method_comparison": {
            "units_lost_vs_stability": len(stability_only_units) - len(valid_units),
            "units_gained_vs_stability": len(valid_units) - len(stability_only_units),
            "overlap_with_stability": len(np.intersect1d(valid_units, stability_only_units)),
            "stability_only_exclusive": len(np.setdiff1d(stability_only_units, valid_units)),
            "current_method_exclusive": len(np.setdiff1d(valid_units, stability_only_units)),
        },
        "quality_thresholds": {
            "presence_ratio": config_model.export.quality_thresholds.presence_ratio,
            "good_spikes_fraction": config_model.export.quality_thresholds.good_spikes_fraction,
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
        },
    }

    # Save detailed data files
    cluster_summary.to_csv(output_dir / "cluster_summary_full.csv", index=False)
    cluster_summary.iloc[valid_units].to_csv(
        output_dir / "cluster_summary_exported.csv", index=False
    )
    cluster_summary.iloc[stability_only_units].to_csv(
        output_dir / "cluster_summary_stability_only.csv", index=False
    )

    # Save cross-tabulation tables
    cross_tab.to_csv(output_dir / "current_vs_stability_crosstab.csv")

    # Save comprehensive report
    try:
        import yaml

        with open(output_dir / "export_report.yaml", "w") as f:
            yaml.dump(report_data, f, default_flow_style=False)
    except Exception as e:
        logger.warning(f"Failed to save export report: {e}")

    # Create a summary text report for easy reading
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
Units that would be exported (stability-only): {report_data["unit_counts"]["stability_only_method"]}

Method Comparison:
-----------------
Units lost vs stability-only method: {report_data["method_comparison"]["units_lost_vs_stability"]}
Units gained vs stability-only method: {report_data["method_comparison"]["units_gained_vs_stability"]}
Overlap with stability-only method: {report_data["method_comparison"]["overlap_with_stability"]}
Stability-only exclusive units: {report_data["method_comparison"]["stability_only_exclusive"]}
Current method exclusive units: {report_data["method_comparison"]["current_method_exclusive"]}

Thresholds:
- Presence ratio: {config_model.export.quality_thresholds.presence_ratio}
- Good spikes fraction: {config_model.export.quality_thresholds.good_spikes_fraction}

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


def setup_database(cfg: DictConfig):
    """Set up database connection and modules using Pydantic model."""
    # Validate config with Pydantic model
    try:
        config_model = validate_config_with_pydantic(cfg)
        # Pretty print the validated config
    except ValidationError as e:
        logger.error(f"Configuration validation failed in setup_database: {e}")
        raise

    import os

    from dotenv import load_dotenv

    # Load environment variables from .env file
    load_dotenv()
    import datajoint as dj

    # Set database credentials, falling back to environment variables if not provided
    dj.config["database.host"] = config_model.database.host
    dj.config["database.user"] = config_model.database.user or os.environ.get("DJ_USER")
    dj.config["database.password"] = config_model.database.password or os.environ.get("DJ_PASS")

    schema_name = getattr(config_model.database, "schema_name", "acq")

    acq = dj.create_virtual_module(schema_name, schema_name)
    ephys = dj.create_virtual_module("ephys", "ephys")
    stim = dj.create_virtual_module("stimulation", "stimulation")

    return acq, ephys, stim


def setup_logging(log_dir, session_name: str) -> None:
    """Set up comprehensive logging to file and console."""
    from pathlib import Path

    log_dir = Path(log_dir)
    log_dir.mkdir(exist_ok=True, parents=True)

    # Create formatters
    import logging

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


def export_neural_data(
    cfg: DictConfig, db_modules, output_dir, config_model, session_log_dir
) -> None:
    """
    Export neural data from spike data with configurable parameters.

    This function processes single electrode neural data, computes quality metrics,
    applies filtering criteria, bins spikes to a target sampling rate, and saves
    the processed data along with a report.

    Args:
        cfg: Configuration dictionary
        db_modules: Database modules (acq, ephys, stim)
        output_dir: Output directory for exported data
        config_model: Validated configuration model
        session_log_dir: Directory for log files
    """
    response_path = output_dir / f"responses_{config_model.export.target_sampling_rate}Hz"
    if config_model.export.export_suffix:
        response_path = response_path.with_name(
            f"{response_path.name}_{config_model.export.export_suffix}"
        )

    # Check if neural data already exists and overwrite is disabled
    if not cfg.export.overwrite:
        neural_files = [
            "data.mem",
            "meta.yml",
            "meta/means.npy",
            "meta/stds.npy",
            "meta/unit_summary.csv",
        ]
        if response_path.exists():
            all_files_exist = all((response_path / file).exists() for file in neural_files)
            if all_files_exist:
                logger.info(
                    f"Neural data already exists at {response_path} and overwrite is disabled - skipping neural export"
                )
                return
            else:
                logger.info("Incomplete neural data found - will re-export")
    else:
        logger.info("Overwrite enabled - will re-export neural data")

    # Check if we can load pre-computed metrics from no_filtering export
    pre_computed_summary = check_and_load_no_filtering_export(output_dir, cfg)

    # Determine if we need to compute all metrics (for no_filtering export or if pre-computed not available)
    need_full_computation = pre_computed_summary is None

    # Check if current config is no_filtering (all criteria disabled)
    is_no_filtering = is_no_filtering_config(cfg)

    if is_no_filtering and not need_full_computation and not cfg.export.overwrite:
        logger.info(
            "Current config is no_filtering and no_filtering export already exists - skipping duplicate export"
        )
        return

    # Handle single spike path (single electrode)
    config_model.session.spike_path
    spike_paths = ensure_spike_path_is_list(config_model.session.spike_path)
    if len(spike_paths) > 1:
        logger.info(
            f"Multiple spike paths found. Processing only the first one for single electrode export: {spike_paths[0]}"
        )
        spike_paths = [spike_paths[0]]
    logger.info(f"Processing probe: {extract_probe_id(spike_paths[0])}")

    # Calculate recording duration
    probe_id = extract_probe_id(spike_paths[0])
    probe_fs, ephys_offset, ephys_slope = get_probe_parameters(
        db_modules, config_model.session.session_start_time, probe_id
    )
    spike_times_temp, _, _ = load_spike_data(spike_paths[0])
    spike_times_norm_ms_temp, _ = normalize_spike_times(
        spike_times_temp, probe_fs, ephys_offset, ephys_slope
    )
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
        (
            cluster_summary_probe,
            spike_times_ms_probe,
            spike_times_samples_probe,
            probe_id,
            probe_fs,
        ) = process_single_probe(
            spike_paths[0],
            cfg,
            db_modules,
            total_duration_s,
        )

        cluster_summary = cluster_summary_probe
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
            cluster_summary,
            all_binned_spikes,
            all_adjusted_start_time,
            output_dir,
            cfg,
            total_duration_ms,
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
        binned_spikes,
        adjusted_start_time,
        response_path,
        cfg,
        total_duration_ms,
        cluster_summary.iloc[valid_units],
    )

    # Create export report (save in log directory, separate from data)
    if config_model.export.compute_report:
        logger.info("Creating comprehensive export report...")
        create_export_report(cluster_summary, valid_units, cfg, session_log_dir)
        logger.info(f"Report and logs saved to: {session_log_dir}")
    else:
        logger.info("Skipping export report generation (compute_report=False)")


def find_path_with_timestamp_tolerance(
    base_template: str, ephys_time: str, tolerance_seconds: int = 5, tolerance_minutes: int = 0
) -> str:
    """
    Find a file/directory path with timestamp tolerance to handle timing discrepancies.

    Args:
        base_template: Path template with {ephys_time} placeholder
        ephys_time: Target timestamp string (e.g., "2025-06-11_14-51-55")
        tolerance_seconds: Tolerance in seconds for timestamp matching (default: 5)
        tolerance_minutes: Tolerance in minutes for timestamp matching (default: 0)

    Returns:
        str: The first existing path found, or the original path if none found

    Logs warnings when exact match is not found but alternative is used.
    """
    # Try exact match first
    exact_path = base_template.format(ephys_time=ephys_time)
    if os.path.exists(exact_path):
        return exact_path

    logger.warning(f"Exact timestamp path not found: {exact_path}")

    # Parse the timestamp and create variants within tolerance ranges
    try:
        # Split timestamp: "2025-06-11_14-51-55" -> "2025-06-11_14", "51", "55"
        datetime_part, minute_str, second_str = ephys_time.rsplit("-", 2)
        min_int = int(minute_str)
        sec_int = int(second_str)

        # Try variants within tolerance ranges
        tested_variants = []
        
        # Second tolerance range
        sec_range = range(-tolerance_seconds, tolerance_seconds + 1)
        # Minute tolerance range
        min_range = range(-tolerance_minutes, tolerance_minutes + 1)
        
        for min_delta in min_range:
            for sec_delta in sec_range:
                # Skip exact match (already tried)
                if min_delta == 0 and sec_delta == 0:
                    continue

                new_min = min_int + min_delta
                new_sec = sec_int + sec_delta
                
                # Valid ranges
                if 0 <= new_min <= 59 and 0 <= new_sec <= 59:
                    new_min_str = f"{new_min:02d}"
                    new_sec_str = f"{new_sec:02d}"
                    variant_time = f"{datetime_part}-{new_min_str}-{new_sec_str}"
                    variant_path = base_template.format(ephys_time=variant_time)
                    tested_variants.append(variant_time)

                    if os.path.exists(variant_path):
                        logger.warning(
                            f"Using timestamp variant {variant_time} instead of exact {ephys_time}"
                        )
                        logger.info(f"Found alternative path: {variant_path}")
                        return variant_path

        # Log all tested variants for debugging
        logger.error(
            f"No valid path found within ±{tolerance_seconds}s and ±{tolerance_minutes}m tolerance. Tested variants: {tested_variants}"
        )

    except (ValueError, IndexError) as e:
        logger.error(f"Failed to parse timestamp {ephys_time}: {e}")

    # Return original path if no alternatives found (will likely cause downstream error)
    logger.error(f"Returning original non-existent path: {exact_path}")
    return exact_path
