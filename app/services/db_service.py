import re

from sqlalchemy import text
from src.db_handler import DatabaseHandler
from src.data_models import (
    ModelSummary, ModelDetails, ModelVersion, ModelVersionDetails,
    DatasetDetails, DatasetSummary
)


class ModelDbService:
    """Database service for managing ML models, versions, and inference logs.

    This service provides a high-level interface for all database operations
    related to machine learning model management. It acts as an abstraction
    layer between the application logic and the database, handling SQL query
    construction, parameter binding, and result mapping to domain objects.
    """

    def __init__(self, db_handler: DatabaseHandler):
        """Initialize the service with a database handler."""
        self.handler = db_handler

    async def create_model(self, model_name: str, model_type: str) -> dict:
        """Create a new ML model in the database."""
        model_id = re.sub(
            r'[^a-z0-9_]+',
            '',
            model_name.lower().replace(' ', '_')
        )

        query = text(
            "SELECT model_id FROM models WHERE model_id = :model_id"
        )
        params = {"model_id": model_id}
        existing = await self.handler.fetch(query, params)
        if existing:
            raise ValueError(
                f"A model with ID '{model_id}' with name "
                f"{model_name} already exists."
            )

        insert_query = text(
            "INSERT INTO models (model_id, model_name, model_type) "
            "VALUES (:model_id, :model_name, :model_type) "
            "RETURNING model_id, model_name, model_type, created_at"
        )
        params.update({
            "model_name": model_name,
            "model_type": model_type
        })
        new_model = await self.handler.execute(insert_query, params)
        return new_model

    async def get_all_models(self) -> list[ModelSummary]:
        """Retrieves all models with their latest and production versions."""
        query = text(
            "WITH version_summary AS ( "
            "  SELECT model_id, "
            "  MAX(version_number) AS latest_version, "
            "  MAX(CASE WHEN status = 'production' THEN version_number "
            "    ELSE NULL END) AS production_version "
            "  FROM model_versions "
            "  GROUP BY model_id"
            ") "
            "SELECT m.model_id, m.model_name, m.model_type, m.created_at, "
            "COALESCE(vs.latest_version, 0) AS latest_version, "
            "vs.production_version "
            "FROM models m LEFT JOIN version_summary vs "
            "ON m.model_id = vs.model_id "
            "ORDER BY m.created_at DESC"
        )
        records = await self.handler.fetch(query)
        return [ModelSummary(**record) for record in records]

    async def get_model_details(self, model_id: str):
        """Get detailed information about a specific model and its versions."""
        params = {"model_id": model_id}
        query = text(
            "SELECT model_id, model_name, model_type, created_at "
            "FROM models WHERE model_id = :model_id"
        )
        results = await self.handler.fetch(query, params)
        if not results:
            return None
        model_data = results[0]

        query = text(
            "SELECT mv.version_number, d.dataset_name, mv.status, "
            "mv.created_at, mv.hyperparameters, mv.evaluation_metrics "
            "FROM model_versions mv "
            "LEFT JOIN datasets d ON mv.dataset_id=d.dataset_id "
            "WHERE model_id = :model_id "
        )
        results = await self.handler.fetch(query, params)
        model_details = ModelDetails(**model_data)
        model_details.versions = [ModelVersion(**v) for v in results]

        return model_details

    async def get_model_version_details(
            self, model_id: str, version: str | int
    ) -> dict:
        """Get detailed information about a specific model version."""
        params = {"model_id": model_id, "version": version}
        query = text(
            "SELECT mv.model_version_uid, mv.model_id, mv.version_number, "
            "mv.model_path, m.model_type, mv.status "
            "FROM model_versions mv "
            "JOIN models m ON mv.model_id = m.model_id "
            "WHERE mv.model_id = :model_id AND mv.version_number = :version"
        )
        results = await self.handler.fetch(query, params)
        return ModelVersionDetails(**results[0]) if results else None

    async def get_dataset_details(self, dataset_name: str) -> DatasetDetails | None:
        """Retrieve details for a specific dataset by name."""
        query = text(
            "SELECT dataset_id, dataset_name, dataset_path, target_column, created_at "
            "FROM datasets WHERE dataset_name = :dataset_name"
        )
        params = {"dataset_name": dataset_name}
        results = await self.handler.fetch(query, params)
        return DatasetDetails(**results[0]) if results else None

    async def log_inference(
            self,
            model_version_uid: int,
            request_body: dict,
            prediction_score: float
    ) -> int:
        """Log a production inference and return the log ID."""
        query = text(
            "INSERT INTO inference_logs "
            "(model_version_uid, request_body, prediction_score) "
            "VALUES (:model_version_uid, :request_body, :prediction_score) "
            "RETURNING log_id"
        )
        params = {
            "model_version_uid": model_version_uid,
            "request_body": request_body,
            "prediction_score": prediction_score
        }
        result = await self.handler.execute(query, params)
        return result[0]["log_id"]

    async def create_model_version(
            self,
            model_id: str,
            version_number: int,
            dataset_id: int,
            model_path: str,
            hyperparameters: dict,
            status: str = "training"
    ) -> int:
        """Create a new version of an existing model."""
        query = text(
            "INSERT INTO model_versions "
            "(model_id, version_number, dataset_id, model_path, "
            "hyperparameters, status) "
            "VALUES (:model_id, :version_number, :dataset_id, :model_path, "
            ":hyperparameters, :status) "
            "RETURNING model_version_uid"
        )
        params = {
            "model_id": model_id,
            "version_number": version_number,
            "dataset_id": dataset_id,
            "model_path": model_path,
            "hyperparameters": hyperparameters,
            "status": status
        }
        result = await self.handler.execute(query, params)
        return result[0]["model_version_uid"]

    async def update_model_version_status(
            self,
            model_version_uid: int,
            status: str,
            evaluation_metrics: dict = None
    ):
        """Update the model status and optionally add evaluation metrics."""
        if evaluation_metrics:
            query = text(
                "UPDATE model_versions "
                "SET status = :status, evaluation_metrics = :evaluation_metrics "
                "WHERE model_version_uid = :model_version_uid"
            )
            params = {
                "model_version_uid": model_version_uid,
                "status": status,
                "evaluation_metrics": evaluation_metrics
            }
        else:
            query = text(
                "UPDATE model_versions "
                "SET status = :status "
                "WHERE model_version_uid = :model_version_uid"
            )
            params = {
                "model_version_uid": model_version_uid,
                "status": status
            }

        await self.handler.execute(query, params)

    async def get_all_datasets(self) -> list[DatasetSummary]:
        """Retrieve all available datasets."""
        query = text(
            "SELECT dataset_id, dataset_name, description, row_count, created_at "
            "FROM datasets ORDER BY created_at DESC"
        )
        results = await self.handler.fetch(query)
        return [DatasetSummary(**record) for record in results]

    async def update_ground_truth_label(self, log_id: int, ground_truth_label: bool):
        """Update the ground truth label for a logged prediction."""
        query = text(
            "UPDATE inference_logs "
            "SET ground_truth_label = :ground_truth_label, label_updated_at = NOW() "
            "WHERE log_id = :log_id"
        )
        params = {
            "log_id": log_id,
            "ground_truth_label": bool(ground_truth_label)
        }
        await self.handler.execute(query, params)
