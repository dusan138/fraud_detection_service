import pandas as pd
import numpy as np
import json

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score

from services.db_service import ModelDbService
from src.classifiers import (
    Classifier, RandomForestWrapper, XGBoostWrapper, LightGBMWrapper
)
from src.utils import log
from src.config import RANDOM_STATE, PROB_THRESHOLD

CLASSIFIER_MAP = {
    "RandomForestClassifier": RandomForestWrapper,
    "XGBClassifier": XGBoostWrapper,
    "LGBMClassifier": LightGBMWrapper
}


def get_classifier_class(model_type: str) -> Classifier:
    """Get a classifier class for a given model type."""
    ClassifierClass = CLASSIFIER_MAP.get(model_type, None)
    if not ClassifierClass:
        raise TypeError(
            f"Unsupported model type: {model_type}"
        )

    return ClassifierClass


class ModelService:
    """ML model lifecycle management service.

    This service manages the complete lifecycle of ML models from training to
    inference and performance evaluation.

    The service handles multiple model types (Random Forest, XGBoost, LightGBM)
    through a unified interface, automatically managing file paths,
    data loading, train/test splits, and model evaluation.
    """
    def __init__(self, db_service: ModelDbService):
        """Initialize ModelService with database service and file paths."""
        path = Path(__file__).parent.parent

        self.db_service = db_service
        self.models_dir = (path / "models").resolve()
        self.data_dir = (path / "data").resolve()

    async def predict(
            self, model_id: str, version: str | int, data: list[dict]
    ) -> list[dict]:
        """Load a trained model and make predictions on data.

        Args:
            model_id: The ID of the model that is used.
            version: Version of the model to use for inference.
            data: Features on which to perform the inference.

        Returns:
            A list of dictionaries containing log IDs and prediction scores for
            each prediction.
        """
        version_details = await self.db_service.get_model_version_details(
            model_id, version
        )
        if not version_details:
            raise ValueError(
                f"Model version '{version}' for model '{model_id}' not "
                "found or not available."
            )

        model_path = Path(version_details.model_path)

        ClassifierClass = get_classifier_class(version_details.model_type)

        classifier = ClassifierClass.load(model_path)

        inference_df = pd.DataFrame(data)
        predictions = classifier.predict(inference_df)

        version_uid = version_details.model_version_uid
        results = []
        for idx, record in enumerate(data):
            prediction_score = predictions[idx]["prediction_score"]

            if isinstance(prediction_score, np.floating):
                prediction_score = float(prediction_score)
            elif isinstance(prediction_score, np.integer):
                prediction_score = int(prediction_score)

            log_id = await self.db_service.log_inference(
                model_version_uid=version_uid,
                request_body=json.dumps(record),
                prediction_score=prediction_score
            )
            results.append(
                {"log_id": log_id, "prediction_score": prediction_score}
            )

        return results

    async def train_new_version(
            self, model_id: str, dataset_name: str, hyperparameters: dict
    ) -> dict:
        """Train a new version of the model with specified hyperparameters and
            dataset.

        """
        model_details = await self.db_service.get_model_details(model_id)
        if not model_details:
            raise ValueError(f"Model with ID '{model_id}' not found.")

        dataset_details = \
            await self.db_service.get_dataset_details(dataset_name)
        if not dataset_details:
            raise ValueError(f"Dataset with name '{dataset_name}' not found.")

        new_version_number = max(
            [mv.version_number for mv in model_details.versions]
        ) + 1
        model_path = (
            self.models_dir
            / model_id
            / f"{new_version_number}.joblib"
        ).resolve()

        model_version_uid = await self.db_service.create_model_version(
            model_id=model_id,
            version_number=new_version_number,
            dataset_id=dataset_details.dataset_id,
            model_path=str(model_path),
            hyperparameters=json.dumps(hyperparameters),
        )
        log(f"Created new version: {model_version_uid}", "info")

        try:
            data_path = self.data_dir / dataset_details.dataset_path
            df = pd.read_csv(data_path)
            target_column = dataset_details.target_column

            ClassifierClass = get_classifier_class(model_details.model_type)

            X = df.drop(columns=[target_column])
            y = df[target_column]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
            )
            train_df = pd.concat([X_train, y_train], axis=1)

            classifier = ClassifierClass(hyperparameters)
            log(
                f"Training model {model_details.model_type} with "
                f"hyperparameters {hyperparameters}", "info"
            )
            classifier.train(train_df, target_column)

            test_predicts = classifier.predict(X_test)
            y_pred_proba = [pred["prediction_score"] for pred in test_predicts]
            y_pred = [
                1 if prob >= PROB_THRESHOLD else 0
                for prob in y_pred_proba
            ]
            metrics = {
                "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
                "f1_score": f1_score(y_test, y_pred),
                "roc_auc": roc_auc_score(y_test, y_pred_proba)
            }

            log(f"Model evaluation metrics: {metrics}", "info")

            classifier.save(model_path)
            log(f"Model saved to: {model_path}", "info")

            await self.db_service.update_model_version_status(
                model_version_uid=model_version_uid,
                status="trained",
                evaluation_metrics=json.dumps(metrics)
            )
            return {
                "model_version_uid": model_version_uid,
                "version_number": new_version_number,
                "status": "trained",
                "model_path": str(model_path),
                "evaluation_metrics": metrics
            }

        except Exception as e:
            # Update status to failed if training fails
            await self.db_service.update_model_version_status(
                model_version_uid=model_version_uid,
                status="failed"
            )
            log(
                f"Training failed for model version "
                f"{model_version_uid}: {str(e)}",
                "error"
            )
            raise e
