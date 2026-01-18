"""
SHAP explainability utilities
"""
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from typing import Any, List

logger = logging.getLogger(__name__)


class ExplainabilityAnalyzer:
    """Analyze model predictions with SHAP"""
    
    def __init__(self, model: Any, X_data: pd.DataFrame):
        self.model = model
        self.X_data = X_data
        self.explainer = None
        self.shap_values = None
    
    def create_explainer(self, max_samples: int = 100):
        """Create SHAP explainer"""
        logger.info("Creating SHAP explainer...")
        
        # Sample data for faster computation
        if len(self.X_data) > max_samples:
            X_sample = self.X_data.sample(n=max_samples, random_state=42)
        else:
            X_sample = self.X_data
        
        try:
            # Try TreeExplainer for tree-based models
            self.explainer = shap.TreeExplainer(self.model)
            logger.info("Using TreeExplainer")
        except:
            try:
                # Fall back to KernelExplainer
                self.explainer = shap.KernelExplainer(
                    self.model.predict_proba,
                    X_sample
                )
                logger.info("Using KernelExplainer")
            except:
                # Final fallback to LinearExplainer
                self.explainer = shap.LinearExplainer(self.model, X_sample)
                logger.info("Using LinearExplainer")
    
    def calculate_shap_values(self):
        """Calculate SHAP values"""
        logger.info("Calculating SHAP values...")
        self.shap_values = self.explainer.shap_values(self.X_data)
        return self.shap_values
    
    def get_feature_importance(self, top_n: int = 10) -> pd.DataFrame:
        """Get top N important features based on mean absolute SHAP values"""
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # Handle different SHAP output formats
        if isinstance(self.shap_values, list):
            # For classification, use SHAP values for positive class
            shap_vals = np.abs(self.shap_values[1])
        else:
            shap_vals = np.abs(self.shap_values)
        
        mean_abs_shap = np.mean(shap_vals, axis=0)
        
        importance_df = pd.DataFrame({
            'feature': self.X_data.columns,
            'importance': mean_abs_shap
        }).sort_values('importance', ascending=False).head(top_n)
        
        return importance_df
    
    def plot_summary(self, plot_type: str = 'bar', top_n: int = 15):
        """Plot SHAP summary"""
        if self.shap_values is None:
            self.calculate_shap_values()
        
        logger.info(f"Creating {plot_type} plot...")
        
        try:
            shap.summary_plot(
                self.shap_values,
                self.X_data,
                plot_type=plot_type,
                max_display=top_n,
                show=False
            )
            return plt.gcf()
        except Exception as e:
            logger.error(f"Error creating SHAP plot: {e}")
            return None
    
    def plot_dependence(self, feature_idx: int = 0):
        """Plot SHAP dependence plot for a feature"""
        if self.shap_values is None:
            self.calculate_shap_values()
        
        try:
            shap.dependence_plot(
                feature_idx,
                self.shap_values,
                self.X_data,
                show=False
            )
            return plt.gcf()
        except Exception as e:
            logger.error(f"Error creating dependence plot: {e}")
            return None
    
    def get_prediction_explanation(self, sample_idx: int = 0):
        """Get explanation for a specific prediction"""
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # Handle different SHAP output formats
        if isinstance(self.shap_values, list):
            shap_vals = self.shap_values[1][sample_idx]
        else:
            shap_vals = self.shap_values[sample_idx]
        
        explanation_df = pd.DataFrame({
            'feature': self.X_data.columns,
            'value': self.X_data.iloc[sample_idx].values,
            'shap_value': shap_vals
        }).sort_values('shap_value', ascending=False, key=abs)
        
        return explanation_df
