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


class SessionConfig(BaseModel):
    """Session configuration model."""
    name: str
    session_start_time: int
    stim_path: Optional[str]
    spike_path: Union[str, List[str]]
    train_tier: Optional[str]
    test_tier: Optional[str]
    subject_id: int


class Config(BaseModel):
    """Main configuration model."""
    database: DatabaseConfig
    export: ExportConfig
    processing: ProcessingConfig
    stability: StabilityConfig
    session: SessionConfig