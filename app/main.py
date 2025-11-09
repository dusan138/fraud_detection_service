from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException

from src.utils import log
from src.db_handler import DatabaseHandler
from src.config import DATABASE_URL, POOL_SIZE
from services.db_service import ModelDbService
from services.model_service import ModelService


@asynccontextmanager
async def lifespan(app: FastAPI):
    db_handler = await DatabaseHandler.create(DATABASE_URL, POOL_SIZE)

    app.state.db_service = ModelDbService(db_handler)
    app.state.model_service = ModelService(app.state.db_service)

    yield

    if hasattr(app.state, "db_service"):
        await app.state.db_service.handler.dispose()

app = FastAPI(
    title="Fraud Detection Sevice",
    lifespan=lifespan
)


def get_db_service() -> ModelDbService:
    return app.state.db_service


def get_model_service() -> ModelService:
    return app.state.model_service


@app.get("/models")
async def get_models(request: Request):
    """Retrieves a list of all models in the database."""
    db_service = get_db_service()

    try:
        models = await db_service.get_all_models()
        return {
            "status": "success",
            "data": models
        }
    except Exception as e:
        log(f"Error fetching models: {e}", "exception")
        raise HTTPException(
            status_code=500, detail="Error fetching models from database."
        )


@app.get("/models/{model_id}")
async def get_model_details(model_id: str):
    """Retrieves detailed overview of a model."""
    db_service = get_db_service()

    try:
        model = await db_service.get_model_details(model_id)

        if model is None:
            raise HTTPException(
                status_code=404, detail=f"Model '{model_id}' not found."
            )

        return {
            "status": "success",
            "data": model
        }
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        log(f"Error fetching details for model '{model_id}': {e}", "exception")
        raise HTTPException(
            status_code=500,
            detail="Error fetching model details from database."
        )


@app.post("/models")
async def add_model(request: Request):
    """Adds a model to the models table."""
    db_service = get_db_service()

    try:
        model_details = await request.json()
        new_model = await db_service.create_model(**model_details)
        return {
            "status": "success",
            "message": "Model created successfully.",
            "data": new_model
        }
    except ValueError as ve:
        raise HTTPException(status_code=409, detail=str(ve))
    except Exception as e:
        log(f"Error creating model: {e}", "exception")
        raise HTTPException(
            status_code=500, detail="Error creating model in database."
        )


@app.post("/models/{model_id}/train")
async def train_model(model_id: str, request: Request):
    """Trains a model on specified dataset."""
    model_service = get_model_service()
    request_data = await request.json()

    try:
        result = await model_service.train_new_version(
            model_id=model_id,
            dataset_name=request_data.get("dataset_name"),
            hyperparameters=request_data.get("hyperparameters")
        )
        return {
            "status": "success",
            "message": "Model training started.",
            "data": result
        }
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        log(f"Error training model '{model_id}': {e}", "exception")
        raise HTTPException(
            status_code=500,
            detail="Error occurred during model training."
        )


@app.post("/models/{model_id}/predict")
async def predict(model_id: str, request: Request):
    """Predicts on a given data."""
    model_service = get_model_service()
    request_data = await request.json()

    try:
        predictions = await model_service.predict(
            model_id=model_id,
            version=request_data.get("version"),
            data=request_data.get("data")
        )
        return {
            "status": "success",
            "data": predictions
        }
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        log(f"Error making predictions with model '{model_id}': {e}", "exception")
        raise HTTPException(
            status_code=500,
            detail="Error occurred during prediction."
        )


@app.get("/datasets")
async def get_datasets():
    """Gets all available datasets."""
    db_service = get_db_service()

    try:
        datasets = await db_service.get_all_datasets()
        return {
            "status": "success",
            "data": datasets
        }
    except Exception as e:
        log(f"Error fetching datasets: {e}", "exception")
        raise HTTPException(
            status_code=500,
            detail="Error fetching datasets from database."
        )


@app.put("/labels")
async def update_labels(request: Request):
    """Updates ground truth labels for predictions."""
    db_service = get_db_service()
    request_data = await request.json()

    try:
        updated_count = 0
        for label_update in request_data.get("labels"):
            await db_service.update_ground_truth_label(
                log_id=label_update["log_id"],
                ground_truth_label=label_update["ground_truth_label"]
            )
            updated_count += 1

        return {
            "status": "success",
            "message": f"Updated {updated_count} ground truth labels.",
            "data": {"updated_count": updated_count}
        }
    except Exception as e:
        log(f"Error updating ground truth labels: {e}", "exception")
        raise HTTPException(
            status_code=500,
            detail="Error updating ground truth labels."
        )
