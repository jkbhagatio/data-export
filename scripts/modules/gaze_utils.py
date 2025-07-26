"""Utility functions for gaze data export."""
import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import yaml
import scipy.io
from gaze_analysis.utils.stim import StimReader
from pathlib import Path
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)


def load_stimulus_data(stim_path: str) -> Tuple[object, dict, float]:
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


def process_gaze_data(
    stim_path: str,
    beh_offset: float,
    beh_path: str,
    video_downscale_factor: float,
    blink_detection: Optional[bool] = False,
    blink_acc_threshold: Optional[float] = 1e5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Process gaze data from behavioral tracking.
    
    Args:
        stim_path: Path to stimulus data
        beh_offset: Behavioral offset
        beh_path: Path to behavioral data
        video_downscale_factor: Factor to downscale video
    
    Returns:
        Tuple of (eye_data, timestamps)
    """
    from gaze_analysis.gaze import get_eye_position

    if not blink_detection:
        out = get_eye_position(
            stim_path=stim_path,
            beh_offset=beh_offset,
            beh_path=beh_path,
            as_df=True,
            blink_detection=False
        )
    else:
        out = get_eye_position(
            stim_path=stim_path,
            beh_offset=beh_offset,
            beh_path=beh_path,
            as_df=True,
            blink_detection=True,
            blink_acc_threshold=blink_acc_threshold
        )
    eh = np.array(out[0]["eh_px"] / (2 * video_downscale_factor))  # 3840 => 1920 => 420
    ev = np.array(out[0]["ev_px"] / (2 * video_downscale_factor))  # 2160 => 1080 => 236
    pupil_volt = np.array(out[0]["pupil_volt"])
    times = out[0]["time"]
    eye_data = np.stack([eh, ev, pupil_volt]).T
    times = np.array(times)
    
    return eye_data, times


def create_gaze_metadata(times: np.ndarray) -> dict:
    """
    Create metadata for gaze data.
    
    Args:
        times: Array of timestamps
    
    Returns:
        Metadata dictionary
    """
    return {
        "dtype": "float64",
        "start_time": float(times[0]),
        "is_mem_mapped": True,
        "modality": "sequence",
        "n_signals": 3,
        "n_timestamps": len(times),
        "phase_shift_per_signal": False,
        "sampling_rate": float(1 / np.diff(times).mean()),
        "end_time": float(times[-1]),
    }


def save_gaze_data_file(outpath: Path, eye_data: np.ndarray) -> None:
    """
    Save gaze data to memory-mapped file.
    
    Args:
        outpath: Output path
        eye_data: Eye tracking data
    """
    subpath = outpath / "eye_tracker"
    subpath.mkdir(exist_ok=True, parents=True)
    
    fp = np.memmap(
        filename=(subpath / "data.mem"),
        shape=eye_data.shape,
        dtype="float64",
        mode="w+",
    )
    fp[:] = eye_data[:]
    fp.flush()


def save_gaze_metadata_file(outpath: Path, metadata: dict) -> None:
    """
    Save gaze metadata to YAML file.
    
    Args:
        outpath: Output path
        metadata: Metadata dictionary
    """
    subpath = outpath / "eye_tracker"
    subpath.mkdir(exist_ok=True, parents=True)
    
    filename = f"{subpath}/meta.yml"
    with open(filename, "w") as outfile:
        yaml.dump(metadata, outfile)


def save_gaze_statistics(outpath: Path, eye_data: np.ndarray) -> None:
    """
    Save gaze statistics (means and stds).
    
    Args:
        outpath: Output path
        eye_data: Eye tracking data
    """
    subpath = outpath / "eye_tracker" / "meta"
    subpath.mkdir(exist_ok=True, parents=True)
    
    filename = f"{subpath}/means.npy"
    np.save(filename, np.nanmean(eye_data, axis=0))
    
    filename = f"{subpath}/stds.npy"
    np.save(filename, np.nanstd(eye_data, axis=0))


def create_blinks_directory(outpath: Path) -> None:
    """
    Create directory for blinks data.
    
    Args:
        outpath: Output path
    """
    subpath = outpath / "blinks"
    subpath.mkdir(exist_ok=True, parents=True)


def export_gaze_data(cfg: DictConfig, outpath: Path, stim_path: str, beh_path: str, behav_offset: float) -> None:
    """
    Export gaze data from behavioral tracking.
    
    Args:
        cfg: Configuration object
        outpath: Output path
        stim_path: Stimulus path
        beh_path: Behavior path
        behav_offset: Behavior offset
    """
    # Extract gaze config parameters
    gaze_cfg = cfg.gaze
    video_downscale_factor = gaze_cfg.video_downscale_factor
    
    # Process gaze data
    eye_data, times = process_gaze_data(
        stim_path=stim_path,
        beh_offset=behav_offset,
        beh_path=beh_path,
        video_downscale_factor=video_downscale_factor,
        blink_detection=gaze_cfg.blink_detection,
        blink_acc_threshold=gaze_cfg.blink_acc_threshold,
    )
    
    # Create metadata
    metadata = create_gaze_metadata(times)
    
    # Save data and metadata
    save_gaze_data_file(outpath, eye_data)
    save_gaze_metadata_file(outpath, metadata)
    save_gaze_statistics(outpath, eye_data)
    create_blinks_directory(outpath)
    
    logger.info("Gaze data export completed successfully.")