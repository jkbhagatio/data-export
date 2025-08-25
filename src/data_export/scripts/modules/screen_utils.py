"""Utility functions for screen data export."""

import logging
from pathlib import Path

import cv2
import numpy as np
import yaml
from omegaconf import DictConfig
from tqdm import tqdm

logger = logging.getLogger(__name__)


def validate_trial_data(
    sr, active_trial: int, frame_t_min: float, frame_t_max: float, max_delta_pauses: float
) -> int | None:
    """
    Validate trial data and return trial index if valid, None otherwise.

    Args:
        sr: StimReader object
        active_trial: Index of the trial to validate
        frame_t_min: Minimum acceptable frame duration
        frame_t_max: Maximum acceptable frame duration
        max_delta_pauses: Maximum allowed time difference for pause events

    Returns:
        Trial index if valid, None otherwise
    """
    r = sr.trial_info.iloc[active_trial]

    if not r["validTrial"]:
        return None

    n_frames = np.sum(r["cond"]["frame_num"])
    trial_timestamps = sr.get_events(
        trial=active_trial, events=["showSubStimulus", "pauseStim", "resumeStim"]
    )
    col2 = np.array([row[1] for row in trial_timestamps])
    n_frame_events = (col2 == "showSubStimulus").sum()

    pause_timestamps = sr.get_events(trial=active_trial, events=["pauseStim"])
    resume_timestamps = sr.get_events(trial=active_trial, events=["resumeStim"])
    pause_timestamps = np.array([row[2] for row in pause_timestamps])
    resume_timestamps = np.array([row[2] for row in resume_timestamps])

    swapTimes = r["swapTimes"]
    t_diff = np.diff(swapTimes)[2:-2] / 1000

    # Condition 1: pauses and resume event logs must be present together
    if len(resume_timestamps) != len(pause_timestamps):
        logger.warning(
            f"trial = {active_trial}, INCONSISTENT PAUSE/RESUME. n_pause = {len(pause_timestamps)}, n_resume = {len(resume_timestamps)}"
        )
        return None

    # Condition 2: frames displayed must match number of frames requested
    if n_frames != n_frame_events:
        logger.warning(
            f"trial = {active_trial}, requested frames = {n_frames}, recorded frame events = {n_frame_events}"
        )
        return None

    n_pauses = len(pause_timestamps)
    if n_pauses == 0:
        if len(t_diff) != n_frames:
            logger.warning(
                f"trial = {active_trial}, INCONSISTENT swaptimes. n_frames = {n_frames}, n_swaptimes = {len(t_diff)}"
            )
            return None
        else:
            return active_trial
    elif n_pauses > 0:
        n_swap_pauses = len(t_diff[(t_diff < frame_t_min) + (t_diff > frame_t_max)])
        pause_dur_events = resume_timestamps - pause_timestamps
        n_pause = len(pause_dur_events)
        if n_swap_pauses == n_pause:
            inds = np.where((t_diff < frame_t_min) + (t_diff > frame_t_max))[0]
            pause_timestamps_from_swaps = (
                swapTimes[inds + 1] / 1000
            )  # to bring the times into seconds
            delta_between_pauses = np.array(
                [np.abs(pause_timestamps - i).min() for i in pause_timestamps_from_swaps]
            )
            if not np.any(delta_between_pauses > max_delta_pauses):
                return active_trial

    return None


def process_video_frames(
    trial,
    video_paths: list[str],
    frames_per_video: list[int],
    swapTimes: np.ndarray,
    frame_t_min: float,
    frame_t_max: float,
    new_w: int,
    new_h: int,
    gray_value: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Process video frames for a trial.

    Args:
        trial: Trial data
        video_paths: List of paths to video files
        frames_per_video: Number of frames per video
        swapTimes: Array of swap times
        frame_t_min: Minimum acceptable frame duration
        frame_t_max: Maximum acceptable frame duration
        new_w: Target width for resized frames
        new_h: Target height for resized frames
        gray_value: Gray value for pause frames

    Returns:
        Tuple of (processed_frames, flip_times, total_frames)
    """
    # Try to import VideoDecoder, but make it optional
    try:
        from torchcodec.decoders import VideoDecoder

        TORCHCODEC_AVAILABLE = True
    except ImportError as e:
        logger.warning(f"torchcodec not available: {e}")
        TORCHCODEC_AVAILABLE = False
        VideoDecoder = None

    if not TORCHCODEC_AVAILABLE:
        logger.warning("Skipping video frame processing - torchcodec not available")
        return np.array([]), np.array([]), 0

    all_frames = []
    n_frames = np.sum(frames_per_video)

    # Validate decoder frames
    decoder_frames = 0
    for full_path in video_paths:
        # SpikeGLX stim file has a local path, need to replace with network path
        video_path = full_path.replace("/home/atlab/", "/mnt/enigma-videos/")
        decoder = VideoDecoder(video_path, num_ffmpeg_threads=8)
        decoder_frames += decoder.metadata.num_frames

    assert decoder_frames == n_frames, "Decoder Frame Mismatch. ...Aborting..."

    swapTimes = swapTimes / 1000
    flip_times = swapTimes[2:-3]
    t_diff = np.diff(swapTimes)[2:-2]

    total_frames = 0
    video_frame = 0
    video_idx = 0
    video_path = video_paths[video_idx].replace("/home/atlab/", "/mnt/enigma-videos/")
    decoder = VideoDecoder(video_path, num_ffmpeg_threads=8)
    pause_frame = (np.ones((new_h, new_w, 3)) * gray_value).astype(np.uint8)

    for frame_duration in t_diff:
        if frame_duration < frame_t_min or frame_duration > frame_t_max:
            all_frames.append(pause_frame)
            total_frames += 1
        else:
            frame = decoder[video_frame]

            # cv2 expects HWC, so we permute and transpose after to CWH out
            resized_frame = cv2.resize(
                src=frame.permute(1, 2, 0).numpy(),
                dsize=(new_w, new_h),
                interpolation=cv2.INTER_AREA,
            )

            all_frames.append(resized_frame)

            video_frame += 1
            total_frames += 1

        # Select next video
        if video_frame == frames_per_video[video_idx] and video_idx + 1 < len(video_paths):
            video_frame = 0
            video_idx += 1
            video_path = video_paths[video_idx].replace("/home/atlab/", "/mnt/enigma-videos/")
            decoder = VideoDecoder(video_path, num_ffmpeg_threads=8)

    all_frames = np.stack(all_frames)
    assert len(flip_times) == all_frames.shape[0] == total_frames, "bad video lengths"

    return all_frames, flip_times, total_frames


def add_blank_frame(
    timestamp: float,
    ts_index: int,
    meta_ymls: list[dict],
    screen_content: list,
    gray_value: float,
    new_h: int,
    new_w: int,
    valid: bool = True,
) -> tuple[int, list[dict], list]:
    """
    Add a blank frame to the screen content.

    Args:
        timestamp: Timestamp for the blank frame
        ts_index: Current timestamp index
        meta_ymls: List of metadata YAML entries
        screen_content: List of screen content
        gray_value: Gray value for the blank frame
        new_h: Height of the frame
        new_w: Width of the frame
        valid: Whether this is a valid frame

    Returns:
        Tuple of (updated_ts_index, updated_meta_ymls, updated_screen_content)
    """
    yaml_file = {
        "modality": "blank",
        "num_frames": 1,
        "first_frame_idx": ts_index,
        "interleave_value": gray_value,
        "image_size": [new_h, new_w, 3],
        "tier": None if valid else "invalid",
    }

    screen_content.append(None)
    meta_ymls.append(yaml_file)

    return ts_index + 1, meta_ymls, screen_content


def add_video_frames(
    trial_timestamps: np.ndarray,
    ts_index: int,
    frames: np.ndarray,
    tier: str,
    movie_id: str,
    trial_idx: int,
    meta_ymls: list[dict],
    screen_content: list,
    valid_trial: bool = True,
) -> tuple[int, list[dict], list]:
    """
    Add video frames to the screen content.

    Args:
        trial_timestamps: Array of timestamps for the trial
        ts_index: Current timestamp index
        frames: Video frames to add
        tier: Tier for the frames (train/validation)
        movie_id: Movie identifier
        trial_idx: Trial index
        meta_ymls: List of metadata YAML entries
        screen_content: List of screen content
        valid_trial: Whether this is a valid trial

    Returns:
        Tuple of (updated_ts_index, updated_meta_ymls, updated_screen_content)
    """
    num_frames = len(frames)

    yaml_file = {
        "modality": "video",
        "num_frames": num_frames,
        "first_frame_idx": ts_index,
        "image_size": [num_frames] + list(frames.shape[1:]),
        "tier": tier,
        "movie_id": movie_id,
        "trial_idx": trial_idx,
        "valid_trial": valid_trial,
    }

    screen_content.append(frames)
    assert len(frames) == num_frames, "inconsistent video length"

    meta_ymls.append(yaml_file)

    return ts_index + num_frames, meta_ymls, screen_content


def save_screen_metadata(outpath: Path) -> None:
    """
    Save screen metadata.

    Args:
        outpath: Output path
    """
    subpath = outpath / "screen"
    subpath.mkdir(exist_ok=True, parents=True)

    filename = f"{subpath}/meta.yml"
    with open(filename, "w") as outfile:
        yaml.dump({"modality": "screen"}, outfile)


def save_screen_statistics(outpath: Path, screen_content: list, screen_cfg) -> None:
    """
    Save screen statistics (means and stds).

    Args:
        outpath: Output path
        screen_content: List of screen content
        screen_cfg: Screen configuration
    """
    subpath = outpath / "screen" / "meta"
    subpath.mkdir(exist_ok=True, parents=True)

    video_content = []
    for k in screen_content:
        if k is not None and len(k.shape) == 4:
            video_content.append(k)

    if video_content:
        video_content = np.vstack(video_content)

        # Use configured mean/std if available, otherwise compute from data
        if screen_cfg.normalization is not None and hasattr(screen_cfg.normalization, 'means') and hasattr(screen_cfg.normalization, 'stds'):
            video_mean = np.array(screen_cfg.normalization.means)
            video_std = np.array(screen_cfg.normalization.stds)
        else:
            video_mean = video_content[:10000].mean((0, 1, 2))  # Use first 10k frames
            video_std = video_content[:10000].std((0, 1, 2))

        filename = f"{subpath}/means.npy"
        np.save(filename, video_mean)

        filename = f"{subpath}/stds.npy"
        np.save(filename, video_std)


def save_screen_data_files(outpath: Path, meta_ymls: list[dict], screen_content: list, screen_cfg) -> None:
    """
    Save screen data files.

    Args:
        outpath: Output path
        meta_ymls: List of metadata YAML entries
        screen_content: List of screen content
        screen_cfg: Screen configuration
    """
    subpath_meta = outpath / "screen" / "meta"
    subpath_meta.mkdir(exist_ok=True, parents=True)

    subpath_data = outpath / "screen" / "data"
    subpath_data.mkdir(exist_ok=True, parents=True)

    # Check if normalization is required but not provided
    if screen_cfg.save_as_normalized and screen_cfg.normalization is None:
        raise ValueError("save_as_normalized is True but normalization parameters (means/stds) are not provided in config")

    # Save files
    for i, (yml, data) in tqdm(
        enumerate(zip(meta_ymls, screen_content, strict=True)), total=len(meta_ymls)
    ):
        yml_filename = f"{subpath_meta}/{i:05d}.yml"
        data_filename = f"{subpath_data}/{i:05d}.npy"

        # Save yamls
        with open(yml_filename, "w") as outfile:
            yaml.dump(yml, outfile)

        # Save numpy arrays
        if data is not None:
            # Apply z-scoring if requested
            if screen_cfg.save_as_normalized:
                # Convert means and stds to numpy arrays
                means = np.array(screen_cfg.normalization.means)
                stds = np.array(screen_cfg.normalization.stds)
                
                # Apply z-scoring: subtract mean and divide by std
                data = (data - means) / stds
            
            # If dtype is specified, convert the data to that dtype before saving
            if screen_cfg.dtype is not None and len(data.shape) == 4:
                # Convert string dtype to numpy dtype
                if isinstance(screen_cfg.dtype, str):
                    if screen_cfg.dtype == "uint8":
                        numpy_dtype = np.uint8
                    elif screen_cfg.dtype == "float16":
                        numpy_dtype = np.float16
                    elif screen_cfg.dtype == "float32":
                        numpy_dtype = np.float32
                    else:
                        raise ValueError(f"Unsupported dtype: {screen_cfg.dtype}. Must be one of: uint8, float16, float32")
                else:
                    numpy_dtype = screen_cfg.dtype
                data = data.astype(numpy_dtype)
                
            np.save(data_filename, data)


def save_screen_timestamps(outpath: Path, timestamps: list[float]) -> None:
    """
    Save screen timestamps.

    Args:
        outpath: Output path
        timestamps: List of timestamps
    """
    subpath = outpath / "screen"
    subpath.mkdir(exist_ok=True, parents=True)

    filename = f"{subpath}/timestamps.npy"
    np.save(filename, np.array(timestamps))


def export_screen_data(cfg: DictConfig, outpath: Path, stim_path: str) -> None:
    """
    Export screen data from stimulus videos.

    Args:
        cfg: Configuration object
        outpath: Output path
        stim_path: Stimulus path
    """
    # Try to import VideoDecoder, but make it optional
    try:
        from torchcodec.decoders import VideoDecoder
    except ImportError as e:
        logger.warning(f"torchcodec not available: {e}")
        return

    # Check if screen data already exists and overwrite is disabled
    screen_path = outpath / "screen"
    screen_files = ["meta.yml", "timestamps.npy"]
    screen_folders = ["meta", "data"]

    if not cfg.export.overwrite:
        # Check if all required files and folders exist
        if screen_path.exists():
            all_files_exist = all((screen_path / file).exists() for file in screen_files)
            all_folders_exist = all(
                (screen_path / folder).exists() and any((screen_path / folder).iterdir())
                for folder in screen_folders
            )

            if all_files_exist and all_folders_exist:
                logger.info(
                    "Screen data already exists and overwrite is disabled - skipping screen export"
                )
                return
            else:
                logger.info("Incomplete screen data found - will re-export")
    else:
        logger.info("Overwrite enabled - will re-export screen data")
    from gaze_analysis.utils.stim import StimReader

    # Extract screen config parameters
    screen_cfg = cfg.screen
    frame_t_min = screen_cfg.frame_t_min
    frame_t_max = screen_cfg.frame_t_max
    max_delta_pauses = screen_cfg.max_delta_pauses
    new_w = screen_cfg.new_w
    new_h = screen_cfg.new_h
    frames_in_split = screen_cfg.frames_in_split
    pre_stim_gray_s = screen_cfg.pre_stim_gray_s
    post_stim_gray_s = screen_cfg.post_stim_gray_s
    gray_value = screen_cfg.gray_value

    sr = StimReader(stim_path)

    # Get good trials
    good_trials = []
    for i in range(len(sr.trial_info)):
        trial_idx = validate_trial_data(sr, i, frame_t_min, frame_t_max, max_delta_pauses)
        if trial_idx is not None:
            good_trials.append(trial_idx)

    # Run Video extraction loop
    screen_content = []
    meta_ymls = []
    ts_index = 0

    # Keep track of timestamps separately
    timestamps = []

    for j, trial_idx in tqdm(enumerate(good_trials)):
        trial = sr.trial_info.iloc[trial_idx]
        frames_per_video = trial["cond"]["frame_num"]
        video_paths = trial["cond"]["video_path"]

        # Process video frames
        all_frames, flip_times, total_frames = process_video_frames(
            trial,
            video_paths,
            frames_per_video,
            trial["swapTimes"],
            frame_t_min,
            frame_t_max,
            new_w,
            new_h,
            gray_value,
        )

        tier = "validation" if j % 10 == 0 else "train"

        # Add blanks and videos
        # Blank before the first frame
        ts_index, meta_ymls, screen_content = add_blank_frame(
            flip_times[0] - pre_stim_gray_s,
            ts_index,
            meta_ymls,
            screen_content,
            gray_value,
            new_h,
            new_w,
            valid=True,
        )
        timestamps.append(flip_times[0] - pre_stim_gray_s)

        # Split video into chunks
        for i_split in range(int(np.ceil(total_frames / frames_in_split))):
            split_start = i_split * frames_in_split
            split_end = min((i_split + 1) * frames_in_split, total_frames)
            split_flip_times = flip_times[split_start:split_end]
            split_all_frames = all_frames[split_start:split_end]

            # Add video frames
            ts_index, meta_ymls, screen_content = add_video_frames(
                trial_timestamps=split_flip_times,
                ts_index=ts_index,
                frames=split_all_frames,
                tier=tier,
                movie_id="null",
                trial_idx=trial_idx,
                meta_ymls=meta_ymls,
                screen_content=screen_content,
                valid_trial=True,
            )

            # Add timestamps for each frame
            timestamps.extend(split_flip_times)

        # Blank before the last frame
        ts_index, meta_ymls, screen_content = add_blank_frame(
            trial["swapTimes"][-3] / 1000,  # Convert to seconds
            ts_index,
            meta_ymls,
            screen_content,
            gray_value,
            new_h,
            new_w,
            valid=True,
        )
        timestamps.append(trial["swapTimes"][-3] / 1000)

        # Blank after the last frame
        ts_index, meta_ymls, screen_content = add_blank_frame(
            trial["swapTimes"][-3] / 1000 + post_stim_gray_s,
            ts_index,
            meta_ymls,
            screen_content,
            gray_value,
            new_h,
            new_w,
            valid=False,
        )
        timestamps.append(trial["swapTimes"][-3] / 1000 + post_stim_gray_s)

    # Save screen data
    save_screen_metadata(outpath)
    save_screen_statistics(outpath, screen_content, screen_cfg)
    save_screen_timestamps(outpath, timestamps)

    # Save individual data files
    save_screen_data_files(outpath, meta_ymls, screen_content, screen_cfg)

    logger.info(f"Screen data export completed. Processed {len(good_trials)} valid trials.")
