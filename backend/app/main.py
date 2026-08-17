"""
BirthGuard AI - FastAPI Application
RESTful API for PPH prediction
"""

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import json
from datetime import datetime
import time
import sys
import os

# Resolve project paths relative to this file so the app runs from any location
APP_DIR = os.path.dirname(os.path.abspath(__file__))          # backend/app
PROJECT_ROOT = os.path.normpath(os.path.join(APP_DIR, '..', '..'))  # repo root
ML_DIR = os.path.join(PROJECT_ROOT, 'ml')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

sys.path.insert(0, APP_DIR)
from models import (PatientData, PredictionResponse, SystemStatus, ModelInfo)
from prediction_engine import PredictionEngine

# Initialize FastAPI
app = FastAPI(
    title="BirthGuard AI API",
    description="Postpartum Hemorrhage Prediction System",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
START_TIME = time.time()
prediction_engine = None
model_metadata = None

# Load model on startup
@app.on_event("startup")
async def load_model():
    """Load ML model and metadata on startup"""
    global prediction_engine, model_metadata
    
    try:
        model_path = os.path.join(ML_DIR, 'pph_predictor_model.pkl')
        scaler_path = os.path.join(ML_DIR, 'feature_scaler.pkl')
        metadata_path = os.path.join(ML_DIR, 'model_metadata.json')
        
        prediction_engine = PredictionEngine(model_path, scaler_path, metadata_path)
        
        with open(metadata_path, 'r') as f:
            model_metadata = json.load(f)
        
        print("Model loaded successfully")
        print(f"  AUC Score: {model_metadata['auc_score']}")
        print(f"  Features: {model_metadata['n_features']}")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        prediction_engine = None
        model_metadata = {}

# Root endpoint
@app.get("/", response_model=SystemStatus)
async def root():
    """System health check"""
    return SystemStatus(
        service="BirthGuard AI API",
        version="1.0.0",
        status="operational",
        model_loaded=prediction_engine is not None,
        timestamp=datetime.now().isoformat(),
        uptime_seconds=time.time() - START_TIME
    )

# Model info endpoint
@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get model metadata and performance metrics"""
    if not model_metadata:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model metadata not available"
        )
    
    return ModelInfo(
        model_type=model_metadata['model_type'],
        n_estimators=model_metadata.get('n_estimators'),
        training_date=model_metadata['training_date'],
        n_features=model_metadata['n_features'],
        auc_score=model_metadata['auc_score'],
        top_features=model_metadata.get('top_features', [])
    )

# Prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
async def predict_pph(patient_data: PatientData):
    """
    Make PPH risk prediction for a patient
    
    Args:
        patient_data: Complete patient data including vital signs
        
    Returns:
        Prediction with risk score and recommendations
    """
    if prediction_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction model not loaded"
        )
    
    try:
        # Convert patient data to dict
        patient_dict = patient_data.dict()
        vital_signs = patient_dict.pop('vital_signs')
        
        # Make prediction
        result = prediction_engine.predict(patient_dict, vital_signs)
        
        # Build response
        response = PredictionResponse(
            patient_id=patient_data.patient_id,
            risk_score=result['risk_score'],
            risk_level=result['risk_level'],
            risk_category=result['risk_category'],
            prediction_time=datetime.now().isoformat(),
            confidence=result['confidence'],
            alert_status=result['alert_status'],
            recommended_actions=result['recommended_actions'],
            clinical_indicators=result['clinical_indicators'],
            probability=result['probability']
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )

# Demo patient data endpoint
@app.get("/patients/demo/{risk_type}")
async def get_demo_patient(risk_type: str):
    """
    Get demo patient data for testing
    
    Args:
        risk_type: 'critical' or 'normal'
    """
    if risk_type not in ['critical', 'normal']:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="risk_type must be 'critical' or 'normal'"
        )
    
    try:
        # Load data
        patients_df = pd.read_csv(os.path.join(DATA_DIR, 'patients_master.csv'))
        vitals_df = pd.read_csv(os.path.join(DATA_DIR, 'vital_signs_timeseries.csv'))

        # Only ~320 of the 5000 patients have recorded vital-signs time series.
        # Restrict selection to those, otherwise the picked demo patient can have
        # zero vitals rows and the prediction step below will fail.
        patients_with_vitals = patients_df[patients_df['patient_id'].isin(vitals_df['patient_id'].unique())]

        # Select patient
        if risk_type == 'critical':
            patient = patients_with_vitals[patients_with_vitals['pph_occurred'] == 1].iloc[0]
        else:
            patient = patients_with_vitals[patients_with_vitals['pph_occurred'] == 0].iloc[0]
        
        # Get vital signs
        patient_vitals = vitals_df[vitals_df['patient_id'] == patient['patient_id']]
        
        # Convert to API format
        vitals_list = []
        for _, row in patient_vitals.iterrows():
            vitals_list.append({
                "timestamp": row['timestamp'],
                "heart_rate": float(row['heart_rate']),
                "systolic_bp": float(row['systolic_bp']),
                "diastolic_bp": float(row['diastolic_bp']),
                "mean_arterial_pressure": float(row['mean_arterial_pressure']),
                "spo2": float(row['spo2']),
                "respiratory_rate": float(row['respiratory_rate']),
                "temperature_celsius": float(row['temperature_celsius']),
                "shock_index": float(row['shock_index'])
            })
        
        patient_data = {
            "patient_id": patient['patient_id'],
            "age": int(patient['age']),
            "bmi": float(patient['bmi']),
            "gestational_age_weeks": int(patient['gestational_age_weeks']),
            "gravida": int(patient['gravida']),
            "para": int(patient['para']),
            "previous_pph": int(patient['previous_pph']),
            "anemia": int(patient['anemia']),
            "preeclampsia": int(patient['preeclampsia']),
            "gestational_diabetes": int(patient['gestational_diabetes']),
            "multiple_gestation": int(patient['multiple_gestation']),
            "placenta_previa": int(patient['placenta_previa']),
            "polyhydramnios": int(patient['polyhydramnios']),
            "uterine_fibroids": int(patient['uterine_fibroids']),
            "labor_duration_hours": float(patient['labor_duration_hours']),
            "placenta_delivery_time_min": float(patient['placenta_delivery_time_min']),
            "delivery_method": patient['delivery_method'],
            "baby_weight_kg": float(patient['baby_weight_kg']),
            "hemoglobin_g_dl": float(patient['hemoglobin_g_dl']),
            "hematocrit_percent": float(patient['hematocrit_percent']),
            "platelet_count_k_ul": int(patient['platelet_count_k_ul']),
            "wbc_count_k_ul": float(patient['wbc_count_k_ul']),
            "fibrinogen_mg_dl": int(patient['fibrinogen_mg_dl']),
            "pt_inr": float(patient['pt_inr']),
            "oxytocin_administered": int(patient['oxytocin_administered']),
            "misoprostol_administered": int(patient['misoprostol_administered']),
            "magnesium_sulfate": int(patient['magnesium_sulfate']),
            "vital_signs": vitals_list
        }
        
        return patient_data
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error loading demo patient: {str(e)}"
        )

# Health check endpoint
@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "uptime_seconds": time.time() - START_TIME,
        "model_loaded": prediction_engine is not None,
        "components": {
            "api": "operational",
            "ml_model": "loaded" if prediction_engine else "error",
            "database": "connected"
        }
    }

# Run with uvicorn
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")