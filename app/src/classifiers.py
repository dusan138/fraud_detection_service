from pathlib import Path
from abc import ABC, abstractmethod

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


class Classifier(ABC):
    """Abstract base class for classifier models.
    
    This class defines the interface that all classifier implementations
    must follow for training, prediction, and model persistence.
    """
    def __init__(self, hyperparameters: dict):
        """Initialize classifier with hyperparameters."""
        self.hyperparameters = hyperparameters
        self._model = None

    @abstractmethod
    def predict(self, data: pd.DataFrame) -> list[dict]:
        """Make prediction on new data"""
        pass

    @abstractmethod
    def train(self, data: pd.DataFrame, target_column: str):
        """Train the model on the given dataframe."""
        pass

    @abstractmethod
    def save(self, file_path: Path) -> None:
        """Save a trained model to a file."""
        pass

    @classmethod
    @abstractmethod
    def load(file_path: Path):
        """Load a model from a file."""
        pass


class RandomForestWrapper(Classifier):
    """Random Forest Classifier implementation."""
    def __init__(self, hyperparameters: dict):
        super().__init__(hyperparameters)
        self._model = RandomForestClassifier(**self.hyperparameters)

    def train(self, data: pd.DataFrame, target_column: str):
        X = data.drop(columns=[target_column])
        y = data[target_column]
        self._model.fit(X, y)

    def predict(self, data: pd.DataFrame) -> list[dict]:
        probabilities = self._model.predict_proba(data)[:, 1]
        return [{"prediction_score": prob} for prob in probabilities]

    def save(self, file_path: Path):
        if not file_path.parent.exists():
            file_path.parent.mkdir(parents=True)
        joblib.dump(self, file_path)

    @classmethod
    def load(cls, file_path: Path) -> "RandomForestWrapper":
        if not file_path.exists():
            raise FileNotFoundError(f"No model file found at {file_path}")
        model = joblib.load(file_path)
        return model


class XGBoostWrapper(Classifier):
    """XGBoost classifier implementation."""
    def __init__(self, hyperparameters: dict):
        super().__init__(hyperparameters)
        self._model = XGBClassifier(**self.hyperparameters)

    def train(self, data: pd.DataFrame, target_column: str):
        X = data.drop(columns=[target_column])
        y = data[target_column]
        self._model.fit(X, y)

    def predict(self, data: pd.DataFrame) -> list[dict]:
        probabilities = self._model.predict_proba(data)[:, 1]
        return [{"prediction_score": prob} for prob in probabilities]

    def save(self, file_path: Path):
        if not file_path.parent.exists():
            file_path.parent.mkdir(parents=True)
        joblib.dump(self, file_path)

    @classmethod
    def load(cls, file_path: Path) -> "XGBoostWrapper":
        if not file_path.exists():
            raise FileNotFoundError(f"No model file found at {file_path}")
        model = joblib.load(file_path)
        return model


class LightGBMWrapper(Classifier):
    """LightGBM classifier implementation."""
    def __init__(self, hyperparameters: dict):
        super().__init__(hyperparameters)
        self._model = LGBMClassifier(**self.hyperparameters)

    def train(self, data: pd.DataFrame, target_column: str):
        X = data.drop(columns=[target_column])
        y = data[target_column]
        self._model.fit(X, y)

    def predict(self, data: pd.DataFrame) -> list[dict]:
        probabilities = self._model.predict_proba(data)[:, 1]
        return [{"prediction_score": prob} for prob in probabilities]

    def save(self, file_path: Path):
        if not file_path.parent.exists():
            file_path.parent.mkdir(parents=True)
        joblib.dump(self, file_path)

    @classmethod
    def load(cls, file_path: Path) -> "LightGBMWrapper":
        if not file_path.exists():
            raise FileNotFoundError(f"No model file found at {file_path}")
        model = joblib.load(file_path)
        return model
