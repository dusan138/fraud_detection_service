# Fraud Detection Service

A containerized machine learning service for training, managing, and serving fraud detection models. Built with FastAPI and PostgreSQL, this service provides a complete MLOps pipeline for fraud detection use cases.

## Overview

This project implements a fraud detection API that supports multiple machine learning algorithms (Random Forest, XGBoost, LightGBM) with full model lifecycle management including training, versioning, inference, and performance monitoring.

The project supports multiple type of classifiers, with ability to expand the number of
supported classifiers further. Multiple model versions can be tracked with metadata and full trail of predictions is kept for monitoring.

The project also supports updating with actual outcomes for model evaluation.


## Getting Started

### Prerequisites

- Docker and Docker Compose
- Git

### Installation

1. **Clone the repository**
   ```bash
   git clone git@github.com:dusan138/fraud_detection_service.git
   cd fraud_detector
   ```

2. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

3. **Start the services**
   ```bash
   docker-compose up --build -d
   ```

4. **Verify the installation**
   ```bash
   curl http://localhost:8000/models
   ```

The API will be available at `http://localhost:8000` with interactive documentation at `http://localhost:8000/docs`.

### Sample Data

Place your fraud detection dataset (e.g., from [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)) in the `data/` directory as `creditcard_fraud.csv`.

If you want to run the project with example dummy data in the database, move the `populate_db_with_examples.sql` script to `sql` folder before running `docker-compose up`.

## API Usage

### Train a Model

```bash
curl -X POST "http://localhost:8000/models/fraud_xgboost/train" \
-H "Content-Type: application/json" \
-d '{
  "dataset_name": "creditcard_fraud",
  "hyperparameters": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 6}
}'
```

### Make Predictions

```bash
curl -X POST "http://localhost:8000/models/fraud_xgboost/predict" \
-H "Content-Type: application/json" \
-d '{
  "version": 1,
  "data": [
    {
      "V1": -0.478, "V2": -0.755, "V3": -0.742,
      "Amount": 100.0
    }
  ]
}'
```

### Update Ground Truth Labels

```bash
curl -X PUT "http://localhost:8000/labels" \
-H "Content-Type: application/json" \
-d '{
  "labels": [
    {"log_id": 1, "ground_truth_label": 1},
    {"log_id": 2, "ground_truth_label": 0}
  ]
}'
```

### List Models and Datasets

```bash
# Get all models
curl http://localhost:8000/models

# Get model details
curl http://localhost:8000/models/fraud_xgboost

# Get available datasets
curl http://localhost:8000/datasets
```

## Database Schema

The service uses PostgreSQL with the following main tables:

- **models**: Model definitions and types
- **datasets**: Available training datasets metadata  
- **model_versions**: Trained model versions with hyperparameters and metrics
- **inference_logs**: Audit trail of all predictions made

## Model Evaluation

The service uses metrics optimized for imbalanced fraud detection:

- **Balanced Accuracy**: Handles class imbalance better than standard accuracy
- **F1 Score**: Balances precision and recall for fraud detection
- **ROC AUC**: Threshold-independent performance measure

## Development

### Project Structure

```
fraud_detector/
├── app/
│   ├── main.py              # FastAPI application
│   ├── services/            # Business logic layer
│   ├── src/                 # Core components
│   └── requirements.txt     # Python dependencies
├── sql/                     # Database initialization
├── docker-compose.yaml      # Container orchestration
└── README.md               # This file
```

### Running Tests

```bash
# TODO: Add test instructions once tests are implemented
```

## Areas for Improvement

This project provides a foundation for fraud detection services, but several enhancements could be implemented:

### 1. Asynchronous Training
**Current State**: Model training is synchronous and blocks the API endpoint.

**Improvement**: Implement background job processing for model training:
- Use Celery with Redis/RabbitMQ for task queuing
- Add training status endpoints (in-progress, completed, failed)
- Enable long-running training jobs without blocking API responses
- Implement training progress tracking and cancellation

### 2. Data Drift Detection
**Current State**: No monitoring for changes in input data distribution.

**Improvement**: Add data drift monitoring:
- Implement statistical drift detection (KS test, PSI, etc.)
- Monitor feature distributions over time
- Alert when significant drift is detected
- Automatically trigger model retraining when drift exceeds thresholds
- Dashboard for visualizing drift metrics

### 3. Model Promotion Pipeline
**Current State**: Manual model version management without formal promotion process.

**Improvement**: Implement proper MLOps model promotion:
- Staging environment for model validation
- A/B testing framework for comparing model versions
- Performance gates (minimum accuracy thresholds)
- Automated promotion to production based on performance metrics
- Rollback capabilities for failed deployments