INSERT INTO datasets (dataset_name, dataset_path, description, row_count, feature_schema, target_column) VALUES
('creditcard_fraud', '/app/data/creditcard_fraud.csv', 'https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data', 284807, '{"V1":"float","V2":"float","V3":"float","V4":"float","V5":"float","V6":"float","V7":"float","V8":"float","V9":"float","V10":"float","V11":"float","V12":"float","V13":"float","V14":"float","V15":"float","V16":"float","V17":"float","V18":"float","V19":"float","V20":"float","V21":"float","V22":"float","V23":"float","V24":"float","V25":"float","V26":"float","V27":"float","V28":"float","Amount":"float","Class":"int"}', 'Class');

INSERT INTO models (model_id, model_name, model_type) VALUES
('fraud_xgboost', 'Fraud Detection XGBoost', 'XGBClassifier'),
('fraud_random_forest', 'Fraud Detection Random Forest', 'RandomForestClassifier');

INSERT INTO model_versions (model_id, version_number, model_path, dataset_id, status, hyperparameters, evaluation_metrics) VALUES
(
    'fraud_xgboost', 
    1, 
    '/app/models/fraud_xgboost/1.joblib', 
    1, 
    'production', 
    '{"n_estimators": 100, "max_depth": 6, "learning_rate": 0.1}', 
    '{"balanced_accuracy": 0.98, "f1_score": 0.85, "roc_auc": 0.92}'
),
(
    'fraud_xgboost', 
    2, 
    '/app/models/fraud_xgboost/2.joblib', 
    1, 
    'failed', 
    '{"n_estimators": 150, "max_depth": 8, "learning_rate": 0.05}', 
    NULL
),
(
    'fraud_random_forest', 
    1, 
    '/app/models/fraud_random_forest/1.joblib', 
    1, 
    'archived', 
    '{"n_estimators": 200, "max_depth": 10}', 
    '{"balanced_accuracy": 0.97, "f1_score": 0.82, "roc_auc": 0.90}'
);