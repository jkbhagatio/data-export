"""Pydantic models for data-export configuration."""

from pydantic import BaseModel, field_validator
import typing as t


class DatabaseConfig(BaseModel):
    """Database configuration model."""

    host: str
    user: str | None = None
    password: str | None = None
    schema_name: str


class QualityThresholds(BaseModel):
    """Quality thresholds configuration model."""

    presence_ratio: float
    good_spikes_fraction: float
    variance_explained: float
    loo_slope: float
    lvr_percentile: float = 0.25


class ExportConfig(BaseModel):
    """Export configuration model."""

    target_sampling_rate: int
    export_suffix: str
    output_base_dir: str
    use_functional_criteria: bool
    use_stability_criteria: bool
    use_regularity_criteria: bool
    compute_report: bool
    default_fs: int
    quality_thresholds: QualityThresholds
    overwrite: bool = False
    save_dtype: str | None = None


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
    new_w: int = 640
    new_h: int = 360
    frames_in_split: int = 50
    pre_stim_gray_s: float = 0.3
    post_stim_gray_s: float = 0.3
    gray_value: float = 128.0


class GazeConfig(BaseModel):
    """Gaze export configuration model."""

    video_downscale_factor: float = 3.0
    behavior_mnt_dir: list[str] = ["/mnt/scratch14/"]
    blink_detection: bool = False
    blink_acc_threshold: float = 1.5e5


class SessionConfig(BaseModel):
    """Session configuration model."""

    auto_discover: bool = False
    name: str | None = None
    session_start_time: int
    brain_area: str
    electrode_id: int
    stim_path: str | None = None
    spike_path: str | list[str] | None = None
    train_tier: str | None = None
    test_tier: str | None = None
    subject_id: int | None = None
    beh_path: str | None = None
    beh_offset: float | None = None
    export_gaze: bool = False
    export_screen: bool = False
    subject_to_animal: dict[str, str] | None = None
    database_restrictions: dict[str, str | dict[str, str]] | None = None


class Config(BaseModel):
    """Main configuration model."""

    database: DatabaseConfig
    export: ExportConfig
    processing: ProcessingConfig
    stability: StabilityConfig
    session: SessionConfig
    screen: ScreenConfig
    gaze: GazeConfig
