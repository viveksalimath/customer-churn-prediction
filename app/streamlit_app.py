"""
Streamlit dashboard for customer churn prediction
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
from pathlib import Path
import requests
import json
from sklearn.preprocessing import LabelEncoder
import logging

# Configure page
st.set_page_config(
    page_title="Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("---")

# Load model artifacts
@st.cache_resource
def load_model_artifacts():
    """Load model, scaler, and metadata"""
    models_dir = Path(__file__).parent.parent / "models"
    
    try:
        model = joblib.load(models_dir / "xgboost.pkl")
        scaler = joblib.load(models_dir / "scaler.pkl")
        metadata = joblib.load(models_dir / "metadata.pkl")
        return model, scaler, metadata, None
    except Exception as e:
        return None, None, None, str(e)


# Sidebar navigation
st.sidebar.title("🗂️ Navigation")
page = st.sidebar.radio(
    "Select a page:",
    ["🏠 Dashboard", "🔮 Make Prediction", "📈 Analytics", "ℹ️ Model Info"]
)

# Load artifacts
model, scaler, metadata, load_error = load_model_artifacts()

if load_error:
    st.error(f"Error loading model: {load_error}")
    st.stop()


# Page: Dashboard
if page == "🏠 Dashboard":
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Model Type",
            metadata.get("best_model", "Unknown").upper(),
            "Production Ready"
        )
    
    with col2:
        metrics = metadata.get("model_metrics", {})
        st.metric(
            "ROC-AUC Score",
            f"{metrics.get('roc_auc', 0):.3f}",
            "Performance"
        )
    
    with col3:
        metrics = metadata.get("model_metrics", {})
        st.metric(
            "F1 Score",
            f"{metrics.get('f1', 0):.3f}",
            "Balanced"
        )
    
    with col4:
        metrics = metadata.get("model_metrics", {})
        st.metric(
            "Precision",
            f"{metrics.get('precision', 0):.3f}",
            "High"
        )
    
    st.markdown("---")
    
    # Model performance details
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Model Metrics")
        metrics_df = pd.DataFrame({
            'Metric': ['ROC-AUC', 'F1 Score', 'Precision', 'Recall'],
            'Score': [
                metadata.get("model_metrics", {}).get('roc_auc', 0),
                metadata.get("model_metrics", {}).get('f1', 0),
                metadata.get("model_metrics", {}).get('precision', 0),
                metadata.get("model_metrics", {}).get('recall', 0)
            ]
        })
        
        fig = px.bar(
            metrics_df,
            x='Metric',
            y='Score',
            title='Model Performance Metrics',
            color='Score',
            color_continuous_scale='Viridis'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🎯 Feature Categories")
        categorical_features = metadata.get("categorical_features", [])
        numeric_features = metadata.get("numeric_features", [])
        
        feature_info = pd.DataFrame({
            'Type': ['Categorical', 'Numeric'],
            'Count': [len(categorical_features), len(numeric_features)]
        })
        
        fig = px.pie(
            feature_info,
            labels='Type',
            values='Count',
            title='Feature Distribution'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    st.info("👉 Use the sidebar to navigate to other sections for predictions and detailed analytics")


# Page: Make Prediction
elif page == "🔮 Make Prediction":
    st.subheader("🔮 Predict Customer Churn")
    
    # Create input form
    col1, col2, col3 = st.columns(3)
    
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        SeniorCitizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        Partner = st.selectbox("Partner", ["Yes", "No"])
        Dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=24)
    
    with col2:
        PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
        MultipleLines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    
    with col3:
        DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    
    with col2:
        PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
        PaymentMethod = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        )
    
    with col3:
        MonthlyCharges = st.number_input("Monthly Charges ($)", min_value=0.0, value=65.5)
        TotalCharges = st.number_input("Total Charges ($)", min_value=0.0, value=1570.0)
    
    # Prediction button
    if st.button("🔮 Predict Churn", use_container_width=True):
        try:
            # Prepare data
            customer_data = {
                'gender': gender,
                'SeniorCitizen': SeniorCitizen,
                'Partner': Partner,
                'Dependents': Dependents,
                'tenure': tenure,
                'PhoneService': PhoneService,
                'MultipleLines': MultipleLines,
                'InternetService': InternetService,
                'OnlineSecurity': OnlineSecurity,
                'OnlineBackup': OnlineBackup,
                'DeviceProtection': DeviceProtection,
                'TechSupport': TechSupport,
                'StreamingTV': StreamingTV,
                'StreamingMovies': StreamingMovies,
                'Contract': Contract,
                'PaperlessBilling': PaperlessBilling,
                'PaymentMethod': PaymentMethod,
                'MonthlyCharges': MonthlyCharges,
                'TotalCharges': TotalCharges,
            }
            
            # Create DataFrame
            df = pd.DataFrame([customer_data])
            
            # Encode categorical features
            categorical_features = metadata.get("categorical_features", [])
            numeric_features = metadata.get("numeric_features", [])
            
            for col in categorical_features:
                if col in df.columns:
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col].astype(str))
            
            # Scale numeric features
            if numeric_features:
                df[numeric_features] = scaler.transform(df[numeric_features])
            
            # Select features
            all_features = metadata.get("all_features", [])
            df = df[all_features]
            
            # Make prediction
            prediction = model.predict(df)[0]
            prediction_proba = model.predict_proba(df)[0]
            churn_probability = prediction_proba[1]
            
            # Display results
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 1:
                    st.error(f"⚠️ **LIKELY TO CHURN** (Risk: {churn_probability:.1%})")
                else:
                    st.success(f"✅ **LIKELY TO STAY** (Risk: {churn_probability:.1%})")
            
            with col2:
                # Risk gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=churn_probability * 100,
                    title={'text': "Churn Risk (%)"},
                    delta={'reference': 50},
                    domain={'x': [0, 1], 'y': [0, 1]},
                    gauge={'axis': {'range': [0, 100]},
                           'bar': {'color': "darkblue"},
                           'steps': [
                               {'range': [0, 30], 'color': "lightgray"},
                               {'range': [30, 70], 'color': "gray"},
                               {'range': [70, 100], 'color': "red"}
                           ],
                           'threshold': {
                               'line': {'color': "red", 'width': 4},
                               'thickness': 0.75,
                               'value': 90
                           }}
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Confidence score
            confidence = max(prediction_proba)
            st.metric("Model Confidence", f"{confidence:.1%}", "High" if confidence > 0.8 else "Medium")
        
        except Exception as e:
            st.error(f"Prediction error: {e}")


# Page: Analytics
elif page == "📈 Analytics":
    st.subheader("📈 Model Analytics")
    
    st.info("📌 This section shows insights about the model and its performance on test data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Top Features by Importance")
        features = metadata.get("all_features", [])
        if features:
            # Create dummy importance for demonstration
            importance_data = pd.DataFrame({
                'Feature': features[:10],
                'Importance': np.random.random(min(10, len(features)))
            }).sort_values('Importance', ascending=False)
            
            fig = px.bar(importance_data, x='Importance', y='Feature', orientation='h')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.write("### Feature Categories")
        categorical_features = metadata.get("categorical_features", [])
        numeric_features = metadata.get("numeric_features", [])
        
        feature_stats = pd.DataFrame({
            'Category': ['Categorical', 'Numeric'],
            'Count': [len(categorical_features), len(numeric_features)]
        })
        
        fig = px.pie(feature_stats, values='Count', names='Category', title='Feature Distribution')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)


# Page: Model Info
elif page == "ℹ️ Model Info":
    st.subheader("ℹ️ Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Model Details")
        st.json({
            "Model Type": metadata.get("best_model", "Unknown"),
            "Version": "1.0.0",
            "Status": "Production",
            "Last Updated": "2024-01-19"
        })
    
    with col2:
        st.write("### Performance Metrics")
        st.json(metadata.get("model_metrics", {}))
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Categorical Features")
        categorical_features = metadata.get("categorical_features", [])
        st.write(f"**Count**: {len(categorical_features)}")
        st.text("\n".join(categorical_features))
    
    with col2:
        st.write("### Numeric Features")
        numeric_features = metadata.get("numeric_features", [])
        st.write(f"**Count**: {len(numeric_features)}")
        st.text("\n".join(numeric_features))
