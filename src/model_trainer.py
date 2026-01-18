"""
Model training and evaluation
"""
import logging
from typing import Dict, Tuple, Any
import pickle
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    roc_curve,
    auc,
    classification_report,
)
import xgboost as xgb

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Train and evaluate multiple models"""
    
    def __init__(self, models_dir: Path = None):
        self.models_dir = models_dir or Path("models")
        self.trained_models = {}
        self.metrics = {}
        
    def train_logistic_regression(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        **params
    ) -> LogisticRegression:
        """Train Logistic Regression model"""
        logger.info("Training Logistic Regression...")
        model = LogisticRegression(**params)
        model.fit(X_train, y_train)
        self.trained_models['logistic_regression'] = model
        return model
    
    def train_xgboost(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        **params
    ) -> xgb.XGBClassifier:
        """Train XGBoost model"""
        logger.info("Training XGBoost...")
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train)
        self.trained_models['xgboost'] = model
        return model
    
    def train_random_forest(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        **params
    ) -> RandomForestClassifier:
        """Train Random Forest model"""
        logger.info("Training Random Forest...")
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        self.trained_models['random_forest'] = model
        return model
    
    def evaluate_model(
        self,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str
    ) -> Dict[str, float]:
        """Evaluate model on test set"""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'f1': f1_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
        }
        
        self.metrics[model_name] = metrics
        
        logger.info(f"\n{model_name} Metrics:")
        logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        logger.info(f"  F1 Score: {metrics['f1']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        
        return metrics
    
    def train_all_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_params: Dict[str, Dict]
    ) -> pd.DataFrame:
        """Train all models and return comparison"""
        
        # Train models
        self.train_logistic_regression(X_train, y_train, **model_params['logistic_regression'])
        self.train_xgboost(X_train, y_train, **model_params['xgboost'])
        self.train_random_forest(X_train, y_train, **model_params['random_forest'])
        
        # Evaluate all models
        for model_name, model in self.trained_models.items():
            self.evaluate_model(model, X_test, y_test, model_name)
        
        # Create comparison dataframe
        comparison_df = pd.DataFrame(self.metrics).T
        comparison_df = comparison_df.sort_values('roc_auc', ascending=False)
        
        logger.info("\nModel Comparison:")
        logger.info(comparison_df.to_string())
        
        return comparison_df
    
    def get_best_model(self) -> Tuple[str, Any]:
        """Get best model based on ROC-AUC"""
        best_model_name = max(self.metrics, key=lambda x: self.metrics[x]['roc_auc'])
        return best_model_name, self.trained_models[best_model_name]
    
    def save_model(self, model_name: str, model: Any = None):
        """Save model to disk"""
        if model is None:
            model = self.trained_models.get(model_name)
        
        if model is None:
            logger.error(f"Model {model_name} not found")
            return
        
        model_path = self.models_dir / f"{model_name}.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        logger.info(f"Model saved to {model_path}")
    
    def load_model(self, model_name: str) -> Any:
        """Load model from disk"""
        model_path = self.models_dir / f"{model_name}.pkl"
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        logger.info(f"Model loaded from {model_path}")
        return model
    
    def save_all_models(self):
        """Save all trained models"""
        for model_name in self.trained_models.keys():
            self.save_model(model_name)
