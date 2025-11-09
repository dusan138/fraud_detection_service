-- Store the supported models
CREATE TABLE models (
    model_id VARCHAR(100) PRIMARY KEY,
    model_name VARCHAR(255) NOT NULL,
    model_type  VARCHAR(50) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE datasets(
    dataset_id SERIAL PRIMARY KEY,
    dataset_name VARCHAR(255) UNIQUE NOT NULL,
    dataset_path VARCHAR(512) NOT NULL,
    description text,

    row_count INTEGER,
    feature_schema JSONB,
    target_column VARCHAR(255) NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Store metadata of the model versions
CREATE TABLE model_versions(
    model_version_uid SERIAL PRIMARY KEY,
    model_id VARCHAR(100) NOT NULL,
    version_number INTEGER NOT NULL,

    model_path VARCHAR(512) NOT NULL,

    dataset_id INTEGER NOT NULL,

    status VARCHAR(50) NOT NULL DEFAULT 'pending',

    hyperparameters JSONB,
    evaluation_metrics JSONB,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    FOREIGN KEY (model_id) REFERENCES models(model_id) ON DELETE CASCADE,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id),
    UNIQUE(model_id, version_number)  
);

-- Table to store inference logs
CREATE TABLE inference_logs (
    log_id BIGSERIAL PRIMARY KEY,
    model_version_uid INTEGER NOT NULL,
    
    request_timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    request_body JSONB,
    prediction_score REAL,

    ground_truth_label BOOLEAN,
    label_updated_at TIMESTAMPTZ,

    FOREIGN KEY (model_version_uid) REFERENCES model_versions(model_version_uid)
);

CREATE INDEX idx_models_model_name ON models(model_name);
CREATE INDEX idx_model_versions_model_id_status ON model_versions(model_id, status);
CREATE INDEX idx_inference_logs_timestamp ON inference_logs(request_timestamp);
CREATE INDEX idx_inference_logs_version_id ON inference_logs(model_version_uid);