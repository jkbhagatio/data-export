"""Utility functions for gaze data export."""

import logging
import os
from pathlib import Path

import numpy as np
import yaml
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


def process_gaze_data(
    stim_path: str,
    beh_offset: float,
    beh_path: str,
    original_video_h: int,
    new_h: int,
    blink_detection: bool | None = False,
    blink_acc_threshold: float | None = 1e5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Process gaze data from behavioral tracking.

    Args:
        stim_path: Path to stimulus data
        beh_offset: Behavioral offset
        beh_path: Path to behavioral data
        original_video_h: Original video height
        new_h: New video height

    Returns:
        Tuple of (eye_data, timestamps)
    """
    from gaze_analysis.gaze import get_eye_position

    # Calculate video downscale factor from screen dimensions
    video_downscale_factor = original_video_h / new_h

    if not blink_detection:
        out = get_eye_position(
            stim_path=stim_path,
            beh_offset=beh_offset,
            beh_path=beh_path,
            as_df=True,
            blink_detection=False,
        )
    else:
        out = get_eye_position(
            stim_path=stim_path,
            beh_offset=beh_offset,
            beh_path=beh_path,
            as_df=True,
            blink_detection=True,
            blink_acc_threshold=blink_acc_threshold,
        )
    # Downscale eye position data using calculated factor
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


def export_gaze_data(
    cfg: DictConfig, outpath: Path, stim_path: str, beh_path: str, behav_offset: float
) -> None:
    """
    Export gaze data from behavioral tracking.

    Args:
        cfg: Configuration object
        outpath: Output path
        stim_path: Stimulus path
        beh_path: Behavior path
        behav_offset: Behavior offset
    """
    # Check if gaze data already exists and overwrite is disabled
    gaze_path = outpath / "eye_tracker"
    gaze_files = ["data.mem", "meta.yml", "meta/means.npy", "meta/stds.npy"]

    if not cfg.export.overwrite:
        # Check if all required files exist
        if gaze_path.exists():
            all_files_exist = all((gaze_path / file).exists() for file in gaze_files)
            if all_files_exist:
                logger.info(
                    "Gaze data already exists and overwrite is disabled - skipping gaze export"
                )
                return
            else:
                logger.info("Incomplete gaze data found - will re-export")
    else:
        logger.info("Overwrite enabled - will re-export gaze data")

    # Extract gaze config parameters
    gaze_cfg = cfg.gaze

    # Process gaze data
    eye_data, times = process_gaze_data(
        stim_path=stim_path,
        beh_offset=behav_offset,
        beh_path=beh_path,
        original_video_h=cfg.screen.original_video_h,
        new_h=cfg.screen.new_h,
        blink_detection=gaze_cfg.blink_detection,
        blink_acc_threshold=gaze_cfg.blink_acc_threshold,
    )

    # Create metadata
    metadata = create_gaze_metadata(times)

    # Save data and metadata
    save_gaze_data_file(outpath, eye_data)
    save_gaze_metadata_file(outpath, metadata)
    save_gaze_statistics(outpath, eye_data)

    logger.info("Gaze data export completed successfully.")


def find_behavior_path_with_tolerance(beh_path: str, tolerance_seconds: int = 5, tolerance_minutes: int = 0) -> str:
    """
    Find behavior path with timestamp tolerance for both session and stim timestamps.

    Args:
        beh_path: Original behavior path with timestamps
        tolerance_seconds: Tolerance in seconds for timestamp matching (default: 5)
        tolerance_minutes: Tolerance in minutes for timestamp matching (default: 0)

    Returns:
        str: The first existing path found, or the original path if none found

    Example behavior path: /mnt/scratch14/Malachi/2025-06-11_14-51-55/2025-06-11_14-54-00/BehaviorData%d.h5
    """
    if os.path.exists(beh_path.replace("%d", "0")):  # Check if file with %d=0 exists
        return beh_path

    logger.warning(f"Exact behavior path not found: {beh_path}")

    # Parse the path to extract timestamps
    import re

    timestamp_pattern = r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})"
    timestamps = re.findall(timestamp_pattern, beh_path)

    if len(timestamps) < 2:
        logger.error(f"Could not extract two timestamps from behavior path: {beh_path}")
        return beh_path

    session_time, stim_time = timestamps[0], timestamps[1]
    tested_variants = []

    # Try variants for both timestamps
    # Second tolerance range
    sec_range = range(-tolerance_seconds, tolerance_seconds + 1)
    # Minute tolerance range
    min_range = range(-tolerance_minutes, tolerance_minutes + 1)
    
    for session_min_delta in min_range:
        for session_sec_delta in sec_range:
            for stim_min_delta in min_range:
                for stim_sec_delta in sec_range:
                    # Skip exact match (already tried)
                    if session_min_delta == 0 and session_sec_delta == 0 and stim_min_delta == 0 and stim_sec_delta == 0:
                        continue

                    # Create session time variant
                    try:
                        session_datetime_part, session_minute_str, session_second_str = session_time.rsplit("-", 2)
                        session_min_int = int(session_minute_str) + session_min_delta
                        session_sec_int = int(session_second_str) + session_sec_delta
                        
                        # Valid ranges
                        if not (0 <= session_min_int <= 59 and 0 <= session_sec_int <= 59):
                            continue
                            
                        session_min_variant = f"{session_min_int:02d}"
                        session_sec_variant = f"{session_sec_int:02d}"
                        session_variant = f"{session_datetime_part}-{session_min_variant}-{session_sec_variant}"

                        # Create stim time variant
                        stim_datetime_part, stim_minute_str, stim_second_str = stim_time.rsplit("-", 2)
                        stim_min_int = int(stim_minute_str) + stim_min_delta
                        stim_sec_int = int(stim_second_str) + stim_sec_delta
                        
                        # Valid ranges
                        if not (0 <= stim_min_int <= 59 and 0 <= stim_sec_int <= 59):
                            continue
                            
                        stim_min_variant = f"{stim_min_int:02d}"
                        stim_sec_variant = f"{stim_sec_int:02d}"
                        stim_variant = f"{stim_datetime_part}-{stim_min_variant}-{stim_sec_variant}"

                        # Create variant path
                        variant_path = beh_path.replace(session_time, session_variant).replace(
                            stim_time, stim_variant
                        )
                        variant_key = f"session:{session_variant}, stim:{stim_variant}"
                        tested_variants.append(variant_key)

                        # Check if variant exists (test with %d=0)
                        if os.path.exists(variant_path.replace("%d", "0")):
                            logger.warning(
                                f"Using behavior path variant with {variant_key} instead of exact session:{session_time}, stim:{stim_time}"
                            )
                            logger.info(f"Found alternative behavior path: {variant_path}")
                            return variant_path

                    except (ValueError, IndexError) as e:
                        logger.debug(
                            f"Failed to create variant with session_min_delta={session_min_delta}, session_sec_delta={session_sec_delta}, stim_min_delta={stim_min_delta}, stim_sec_delta={stim_sec_delta}: {e}"
                        )
                        continue

    # Log all tested variants for debugging
    logger.error(
        f"No valid behavior path found within ±{tolerance_seconds}s and ±{tolerance_minutes}m tolerance. Tested variants: {tested_variants[:10]}..."
    )  # Show first 10
    logger.error(f"Returning original non-existent behavior path: {beh_path}")
    return beh_path
