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

acq = dj.create_virtual_module('enigma_acq', 'enigma_acq')

import gaze_analysis
from gaze_analysis.utils.stim import StimReader

## Parameters
## refactor this into proper configs.

frame_t_min = 0.026
frame_t_max = 0.04
max_delta_pauses = 0.05

original_video_h = 1080
new_W = 420
new_H = 236

frames_in_split = 30
pre_stim_gray_s = 0.3
post_stim_gray_s = 0.3

video_downscale_factor = original_video_h / new_H

gray_value = 128.0
pause_frame = (np.ones((new_H, new_W, 3)) * gray_value).astype(np.uint8)


session_start_time = 3833206668351

tables = (acq.Sessions * acq.Ephys * acq.MultiNPTimeToTimestamps * acq.Stimulation * acq.BehaviorTraces)

f = (tables & dict(session_start_time=session_start_time)).fetch(as_dict=True)[0]
stim_path = f["stim_path"]
stim_path = f'/mnt/stor01/{stim_path}/FreeViewingVideoExperimentSynched.mat'
sr = StimReader(stim_path)

# Utilities

# example yaml files

blank_yml = dict(modality="blank",
                 num_frames=1,
                 first_frame_idx=0,
                 interleave_value=gray_value,
                 image_size=[new_H, new_W, 3],
                 tier=None,
                 )

invalid_yml = dict(modality="blank",
                   num_frames=1,
                   first_frame_idx=0,
                   interleave_value=gray_value,
                   image_size=[new_H, new_W, 3],
                   tier="invalid",
                   )

# example yaml for a video with 33 frames
video_yml = dict(modality="video",
                 num_frames=30,
                 first_frame_idx=0,
                 image_size=[30, new_H, new_W, 3],
                 tier="train",
                 movie_id=0,
                 trial_idx=0,
                 valid_trial=True,
                 )


def add_blank(t, ts_index, file_counter, meta_ymls, screen_content, valid=True):
    timestamps.append(t)
    yaml_file = copy(blank_yml) if valid else copy(invalid_yml)
    yaml_file["first_frame_idx"] = ts_index
    screen_content.append(None)
    meta_ymls.append(yaml_file)
    ts_index += 1
    file_counter += 1
    return ts_index, file_counter, timestamps, meta_ymls, screen_content


def add_video(trial_timestamps,
              ts_index,
              file_counter,
              frames,
              tier,
              movie_id,
              trial_idx,
              meta_ymls,
              screen_content,
              valid_trial=True,
              num_frames=1, ):
    assert len(trial_timestamps) == num_frames, "inconsistent video length"
    for frame_timestamp in trial_timestamps:
        timestamps.append(frame_timestamp)

    yaml_file = copy(video_yml)
    yaml_file["tier"] = tier
    yaml_file["movie_id"] = "null"
    yaml_file["trial_idx"] = trial_idx
    yaml_file["first_frame_idx"] = ts_index
    yaml_file["valid_trial"] = valid_trial
    yaml_file["num_frames"] = num_frames

    screen_content.append(frames)
    assert len(frames) == num_frames, "inconsistent video length"

    meta_ymls.append(yaml_file)
    ts_index += num_frames
    file_counter += 1
    return ts_index, file_counter, timestamps, meta_ymls, screen_content

good_trials = []
bad_trials = []
for i, r in enumerate(sr.trial_info.iloc):
    if r["validTrial"]:
        active_trial = i

        # here, store all good trials inside the dataclass

        n_frames = np.sum(r["cond"]["frame_num"])
        trial_timestamps = sr.get_events(trial=active_trial, events=["showSubStimulus", "pauseStim", "resumeStim"])
        col2 = np.array([row[1] for row in trial_timestamps])
        n_frame_events = (col2 == "showSubStimulus").sum()

        pause_timestamps = sr.get_events(trial=active_trial, events=["pauseStim"])
        resume_timestamps = sr.get_events(trial=active_trial, events=["resumeStim"])
        pause_timestamps = np.array([row[2] for row in pause_timestamps])
        resume_timestamps = np.array([row[2] for row in resume_timestamps])

        swapTimes = r["swapTimes"]
        # hardcodede
        t_diff = np.diff(swapTimes)[2:-2] / 1000

        # condition 1: pauses and resume event logs must be present together
        if len(resume_timestamps) != len(pause_timestamps):
            print(
                f"trial = {active_trial}, INCONSISTENT PAUSE/RESUME. n_pause = {len(pause_timestamps)}, n_resume = {len(resume_timestamps)}")
            continue

        # condition 2: frames displayed must match number of frames requested
        if n_frames != n_frame_events:
            print(f"trial = {active_trial}, requested frames = {n_frames}, recorded frame events = {n_frame_events}")
            continue

        n_pauses = (len(pause_timestamps))
        if n_pauses == 0:
            if len(t_diff) != n_frames:
                print(
                    f"trial = {active_trial}, INCONSISTENT swaptimes. n_frames = {n_frames}, n_swaptimes = {len(t_diff)}")
                continue
            else:
                good_trials.append(active_trial)

        elif n_pauses > 0:
            n_swap_pauses = len(t_diff[(t_diff < frame_t_min) + (t_diff > frame_t_max)])
            pause_dur_events = resume_timestamps - pause_timestamps
            n_pause = len(pause_dur_events)
            if n_swap_pauses == n_pause:
                inds = np.where((t_diff < frame_t_min) + (t_diff > frame_t_max))[0]
                pause_timestamps_from_swaps = swapTimes[inds + 1] / 1000  # to bring the times into seconds, hardcoded
                delta_between_pauses = np.array(
                    [np.abs((pause_timestamps - i)).min() for i in pause_timestamps_from_swaps])
                if not np.any(delta_between_pauses > max_delta_pauses):
                    good_trials.append(active_trial)

# log number of good trials: len(good_trials)
# should be done via dataclasses instead

# Run Video extraction loop
# use dataclasses from above

timestamps = []
screen_indeces, screen_content = [], []
meta_ymls = []
ts_index, file_counter = 0, 0

for j, trial_idx in tqdm(enumerate(good_trials)):

    all_frames = []

    trial = sr.trial_info.iloc[trial_idx]
    frames_per_video = (trial["cond"]["frame_num"])
    n_frames = np.sum(frames_per_video)
    video_paths = (trial["cond"]["video_path"])
    decoder_frames = 0
    for n, full_path in enumerate(video_paths):
        start_frame = trial["cond"]["start_frame"][n]
        end_frame = trial["cond"]["end_frame"][n]
        decoder = VideoDecoder(full_path, num_ffmpeg_threads=8, )
        decoder_frames += decoder.metadata.num_frames

    assert decoder_frames == n_frames, "Decoder Frame Mismatch. ...Aborting..."

    swapTimes = trial["swapTimes"] / 1000
    flip_times = swapTimes[2:-3]
    t_diff = np.diff(swapTimes)[2:-2]

    total_frames = 0
    video_frame = 0
    video_idx = 0
    decoder = VideoDecoder(video_paths[video_idx], num_ffmpeg_threads=8, )
    for i, (timestamp, frame_duration) in enumerate(zip(flip_times, t_diff)):

        if frame_duration < frame_t_min or frame_duration > frame_t_max:
            all_frames.append(pause_frame)
            total_frames += 1

        else:
            frame = decoder[video_frame]

            # cv2 expects HWC, so we permute and transpose after to CWH out
            resized_frame = cv2.resize(
                src=frame.permute(1, 2, 0).numpy(),
                dsize=(new_W, new_H),
                interpolation=cv2.INTER_AREA
            )

            all_frames.append(resized_frame)

            video_frame += 1
            total_frames += 1

        # select next video
        if video_frame == frames_per_video[video_idx] and video_idx + 1 < len(video_paths):
            video_frame = 0
            video_idx += 1
            decoder = VideoDecoder(video_paths[video_idx], num_ffmpeg_threads=8, )

    print(total_frames, len(all_frames), n_frames, len(flip_times))

    all_frames = np.stack(all_frames)
    tier = "validation" if j % 10 == 0 else "train"
    assert len(flip_times) == all_frames.shape[0] == total_frames, "bad video lengths"

    ### Add blanks and videos

    # blank before the first frame
    ts_index, file_counter, timestamps, meta_ymls, screen_content = add_blank(
        flip_times[0] - pre_stim_gray_s,
        ts_index,
        file_counter,
        meta_ymls,
        screen_content,
        valid=True,
    )

    for i_split in range(int(np.ceil(total_frames / frames_in_split))):
        split_flip_times = flip_times[(i_split * frames_in_split): (i_split + 1) * frames_in_split]
        split_all_frames = all_frames[(i_split * frames_in_split): (i_split + 1) * frames_in_split]
        split_num_frames = len(split_all_frames)
        # Video itself
        (ts_index, file_counter, timestamps, meta_ymls, screen_content) = add_video(
            trial_timestamps=split_flip_times,
            ts_index=ts_index,
            file_counter=file_counter,
            frames=split_all_frames,
            tier=tier,
            movie_id="null",
            trial_idx=trial_idx,
            meta_ymls=meta_ymls,
            screen_content=screen_content,
            valid_trial=True,
            num_frames=split_num_frames,
        )

    # blank before the first frame
    ts_index, file_counter, timestamps, meta_ymls, screen_content = add_blank(
        swapTimes[-3],  # this index is hardcoded and
        ts_index,
        file_counter,
        meta_ymls,
        screen_content,
        valid=True,
    )

    # blank before the first frame
    ts_index, file_counter, timestamps, meta_ymls, screen_content = add_blank(
        swapTimes[-3] + post_stim_gray_s,
        ts_index,
        file_counter,
        meta_ymls,
        screen_content,
        valid=False,
    )

# Save screen to desired path

outpath = Path(f"/mnt/stor02/enigma/modeling_pipeline/Goliath_sandbox_datasets/{session_start_time}_gaze/")
outpath

subpath = outpath / "screen"
subpath.mkdir(exist_ok=True, parents=True)

filename = f"{subpath}/meta.yml"
with open(filename, "w") as outfile:
    yaml.dump(dict(modality="screen", ), outfile)

subpath = outpath / "screen" / "meta"
subpath.mkdir(exist_ok=True, parents=True)

video_content = []
for k in screen_content:
    if k is not None:
        if len(k.shape) == 4:
            video_content.append(k)
video_content = np.vstack(video_content)

video_mean = video_content[:10000].mean(
    (0, 1, 2))  # it's enough to only use the first 10k frames co calculate the mean/Std
video_std = video_content[:10000].std((0, 1, 2))

filename = f"{subpath}/means.npy"
np.save(filename, video_mean)

filename = f"{subpath}/stds.npy"
np.save(filename, video_std)

subpath_meta = outpath / "screen" / "meta"
subpath_meta.mkdir(exist_ok=True, parents=True)

subpath_data = outpath / "screen" / "data"
subpath_data.mkdir(exist_ok=True, parents=True)

for i, (yml, data) in tqdm(enumerate(zip(meta_ymls, screen_content))):
    yml_filename = f"{subpath_meta}/{i:05d}.yml"
    data_filename = f"{subpath_data}/{i:05d}.npy"

    # safe yamls
    with open(yml_filename, "w") as outfile:
        yaml.dump(yml, outfile)

    # safe numpy arrays
    if data is not None:
        np.save(data_filename, data)

subpath = outpath / "screen"
subpath.mkdir(exist_ok=True, parents=True)

filename = f"{subpath}/timestamps.npy"
np.save(filename, np.array(timestamps))
from gaze_analysis.gaze import get_eye_position, get_eyes_from_dj

beh_path = f["beh_path"]

beh_path = beh_path.replace("/raw/", "/mnt/scratch14/")

behav_offset = f["beh_start_time"] - f["session_start_time"]

out = get_eye_position(stim_path=stim_path, beh_offset=behav_offset, beh_path=beh_path, as_df=True, blink_acc_cutoff=1.5e5,blink_detection=False)

times = np.array(out[0]["time"])

eh = np.array(out[0]["eh_px"] / (2*video_downscale_factor)) # 3840 => 1920 => 420
ev = np.array(out[0]["ev_px"] / (2*video_downscale_factor)) # 2160 => 1080 => 236

pupil_volt = np.array(out[0]["pupil_volt"])

eh_deg = out[0]["eh_deg"]
ev_deg = out[0]["ev_deg"]

times = out[0]["time"]

eye_data = np.stack([eh, ev, pupil_volt]).T

eye_data.shape

subpath = outpath / "eye_tracker"
subpath.mkdir(exist_ok=True, parents=True)

times = np.array(times)

pupil_volt.shape

len(times)

eye_meta = dict(dtype="float64",
     start_time= float(times[0]),
     is_mem_mapped = True,
     modality = "sequence",
     n_signals = 3,
     n_timestamps = len(times),
     phase_shift_per_signal = False,
     sampling_rate = float(1/np.diff(times).mean()),
     end_time = float(times[-1]),
    )

fp = np.memmap(filename = (subpath / "data.mem"),
          shape=eye_data.shape,
          dtype='float64',
          mode="w+",)
fp[:] = data_no_nan[:]
fp.flush()

filename = f"{subpath}/meta.yml"
with open(filename, "w") as outfile:
    yaml.dump(eye_meta, outfile)

_data = np.memmap(subpath / "data.mem",
                dtype="float64",
                mode="r",
                shape=eye_data.shape,)

with open(filename, "r") as file:
    my_meta_data = yaml.load(file, Loader=yaml.SafeLoader)
my_meta_data

subpath = outpath / "eye_tracker" / "meta"
subpath.mkdir(exist_ok=True, parents=True)

filename = f"{subpath}/means.npy"
filename

filename = f"{subpath}/means.npy"
np.save(filename, np.nanmean(_data, axis=0))

filename = f"{subpath}/stds.npy"
np.save(filename, np.nanstd(_data, axis=0))

subpath = outpath / "blinks"
subpath.mkdir(exist_ok=True, parents=True)

blink_meta = dict(dtype="float64",
     start_time= float(times[0]),
     is_mem_mapped = True,
     modality = "sequence",
     n_signals = 1,
     n_timestamps = len(times),
     phase_shift_per_signal = False,
     sampling_rate = float(1/np.diff(times).mean()),
     end_time = float(times[-1]),
    )

blinks = np.isnan(eye_data[:,0]).astype(np.float64)

blinks.sum()

fp = np.memmap(filename = (subpath / "data.mem"),
          shape=blinks.shape,
          dtype='float64',
          mode="w+",)
fp[:] = blinks[:]
fp.flush()

filename = f"{subpath}/meta.yml"
with open(filename, "w") as outfile:
    yaml.dump(blink_meta, outfile)

### reading

subpath = outpath / "blinks"
_data = np.memmap(subpath / "data.mem",
                dtype="float64",
                mode="r",
                shape=blinks.shape,)
filename = f"{subpath}/meta.yml"
with open(filename, "r") as file:
    my_meta_data = yaml.load(file, Loader=yaml.SafeLoader)
my_meta_data
subpath = outpath / "blinks" / "meta"
subpath.mkdir(exist_ok=True, parents=True)
filename = f"{subpath}/means.npy"

filename = f"{subpath}/means.npy"
np.save(filename, np.nanmean(blinks, axis=0))

filename = f"{subpath}/stds.npy"
np.save(filename, np.nanstd(blinks, axis=0))