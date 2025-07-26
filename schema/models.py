"""Pydantic models for data-export configuration."""

from typing import Dict, List, Optional, Union
from pydantic import BaseModel


class DatabaseConfig(BaseModel):
    """Database configuration model."""
    host: str
    user: str
    password: str
    schema_name: str


class QualityThresholds(BaseModel):
    """Quality thresholds configuration model."""
    presence_ratio: float
    good_spikes_fraction: float
    variance_explained: float
    loo_slope: float


class ExportConfig(BaseModel):
    """Export configuration model."""
    target_sampling_rate: int
    export_suffix: str
    output_base_dir: str
    suffix: str
    use_functional_criteria: bool
    use_stability_criteria: bool
    use_regularity_criteria: bool
    compute_report: bool
    default_fs: int
    quality_thresholds: QualityThresholds


class ProcessingConfig(BaseModel):
    """Processing configuration model."""
    n_jobs: int


class StabilityConfig(BaseModel):
    """Stability configuration model."""
    presence_ratio_bin_size_s: int
    enforce_refractory_period: bool


class ScreenConfig(BaseModel):
    """Screen export configuration model."""
    frame_t_min: float = 0.026
    frame_t_max: float = 0.04
    max_delta_pauses: float = 0.05
    original_video_h: int = 1080
    new_w: int = 420
    new_h: int = 236
    frames_in_split: int = 30
    pre_stim_gray_s: float = 0.3
    post_stim_gray_s: float = 0.3
    gray_value: float = 128.0


class GazeConfig(BaseModel):
    """Gaze export configuration model."""
    video_downscale_factor: float = 4.576271186440678  # 1080/236


class SessionConfig(BaseModel):
    """Session configuration model."""
    name: str
    session_start_time: int
    stim_path: Optional[str]
    spike_path: Union[str, List[str]]
    train_tier: Optional[str]
    test_tier: Optional[str]
    subject_id: int
    beh_path: Optional[str] = None
    behav_offset: Optional[float] = None
    export_gaze: bool = False
    export_screen: bool = False


class Config(BaseModel):
    """Main configuration model."""
    database: DatabaseConfig
    export: ExportConfig
    processing: ProcessingConfig
    stability: StabilityConfig
    session: SessionConfig
    screen: ScreenConfig
    gaze: GazeConfig