from datetime import datetime
from dataclasses import dataclass


@dataclass
class ModelCreate:
    model_name: str
    model_type: str


@dataclass
class ModelSummary:
    model_id: str
    model_name: str
    model_type: str
    created_at: datetime
    latest_version: int
    production_version: int | None


@dataclass
class ModelDetails:
    model_id: str
    model_name: str
    model_type: str
    created_at: datetime
    versions: list["ModelVersion"] = None


@dataclass
class ModelVersion:
    version_number: int
    dataset_name: str
    status: str
    created_at: datetime
    hyperparameters: dict
    evaluation_metrics: dict


@dataclass
class ModelVersionDetails:
    model_version_uid: int
    model_id: str
    version_number: int
    model_path: str
    model_type: str
    status: str


@dataclass
class DatasetDetails:
    dataset_id: int
    dataset_name: str
    dataset_path: str
    target_column: str
    created_at: datetime
    description: str = None
    row_count: int = None


@dataclass
class DatasetSummary:
    dataset_id: int
    dataset_name: str
    description: str
    row_count: int
    created_at: datetime


@dataclass
class LabelUpdate:
    log_id: int
    ground_truth_label: bool
