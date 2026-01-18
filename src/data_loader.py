"""
Data loading and preprocessing utilities
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import logging

logger = logging.getLogger(__name__)


def download_telecom_dataset() -> pd.DataFrame:
    """
    Download or load the telecom churn dataset
    Returns a pandas DataFrame with the telecom churn data
    """
    try:
        # Try loading from local file first
        data_path = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
        if data_path.exists():
            df = pd.read_csv(data_path)
            logger.info(f"Loaded dataset from {data_path}")
            return df
        
        # If not available, create a synthetic dataset
        logger.warning("Dataset not found. Creating synthetic dataset...")
        return create_synthetic_churn_dataset()
    
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        return create_synthetic_churn_dataset()


def create_synthetic_churn_dataset(n_samples: int = 7000) -> pd.DataFrame:
    """
    Create a synthetic churn dataset for demonstration
    """
    np.random.seed(42)
    
    data = {
        'customerID': [f'id_{i}' for i in range(n_samples)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples, p=[0.5, 0.5]),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
        'tenure': np.random.randint(0, 72, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.4, 0.3, 0.3]),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.5, 0.25, 0.25]),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
        'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'], n_samples),
        'MonthlyCharges': np.random.uniform(20, 120, n_samples),
        'TotalCharges': np.random.uniform(100, 8000, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable with some correlation to features
    churn_probability = (
        0.3 * (df['Contract'] == 'Month-to-month') +
        0.2 * (df['InternetService'] == 'Fiber optic') +
        0.1 * (df['tenure'] < 12) / 12 +
        0.05 * np.random.random(n_samples)
    )
    df['Churn'] = (np.random.random(n_samples) < churn_probability).astype(int)
    df['Churn'] = df['Churn'].map({1: 'Yes', 0: 'No'})
    
    logger.info(f"Created synthetic dataset with {n_samples} samples")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset
    """
    df = df.copy()
    
    # Remove rows with missing values
    df = df.dropna()
    
    # Convert TotalCharges to numeric (might have spaces)
    if df['TotalCharges'].dtype == 'object':
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df = df.dropna()
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Remove customerID as it's not useful for modeling
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    
    logger.info(f"Data cleaned. Shape: {df.shape}")
    return df


def prepare_features(
    df: pd.DataFrame,
    categorical_features: list,
    numeric_features: list,
    fit_scaler: bool = True,
    scaler: StandardScaler = None,
) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Prepare features: encode categorical and scale numeric
    """
    df = df.copy()
    
    # Encode categorical features
    label_encoders = {}
    for col in categorical_features:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
    
    # Scale numeric features
    if fit_scaler:
        scaler = StandardScaler()
        df[numeric_features] = scaler.fit_transform(df[numeric_features])
    elif scaler is not None:
        df[numeric_features] = scaler.transform(df[numeric_features])
    
    return df, scaler


def load_and_prepare_data(
    categorical_features: list,
    numeric_features: list,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler]:
    """
    Load, clean, and prepare data for modeling
    """
    # Load data
    df = download_telecom_dataset()
    
    # Clean data
    df = clean_data(df)
    
    # Separate target
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    X = df.drop('Churn', axis=1)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Prepare features (fit on train, transform both)
    X_train, scaler = prepare_features(
        X_train, categorical_features, numeric_features, fit_scaler=True
    )
    X_test, _ = prepare_features(
        X_test, categorical_features, numeric_features, fit_scaler=False, scaler=scaler
    )
    
    logger.info(f"Train size: {X_train.shape}, Test size: {X_test.shape}")
    logger.info(f"Churn rate in train: {y_train.mean():.2%}")
    logger.info(f"Churn rate in test: {y_test.mean():.2%}")
    
    return X_train, X_test, y_train, y_test, scaler
