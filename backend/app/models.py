"""
BirthGuard AI - API Data Models
Pydantic models for request/response validation
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from datetime import datetime

class VitalSigns(BaseModel):
    """Single vital signs reading"""
    timestamp: str
    heart_rate: float = Field(..., ge=40, le=180, description="Heart rate in bpm")
    systolic_bp: float = Field(..., ge=70, le=200, description="Systolic BP in mmHg")
    diastolic_bp: float = Field(..., ge=40, le=130, description="Diastolic BP in mmHg")
    mean_arterial_pressure: Optional[float] = Field(None, description="MAP in mmHg")
    spo2: float = Field(..., ge=80, le=100, description="SpO2 percentage")
    respiratory_rate: float = Field(..., ge=8, le=40, description="Respiratory rate per minute")
    temperature_celsius: float = Field(..., ge=35, le=42, description="Temperature in Celsius")
    shock_index: Optional[float] = Field(None, description="Shock index (HR/SBP)")

class PatientData(BaseModel):
    """Complete patient data for prediction"""
    # Identifiers
    patient_id: str
    
    # Demographics
    age: int = Field(..., ge=15, le=50)
    bmi: float = Field(..., ge=15, le=50)
    gestational_age_weeks: int = Field(..., ge=20, le=44)
    
    # Obstetric history
    gravida: int = Field(..., ge=1, le=10)
    para: int = Field(..., ge=0, le=10)
    previous_pph: int = Field(..., ge=0, le=1)
    
    # Risk factors
    anemia: int = Field(..., ge=0, le=1)
    preeclampsia: int = Field(..., ge=0, le=1)
    gestational_diabetes: int = Field(..., ge=0, le=1)
    multiple_gestation: int = Field(..., ge=0, le=1)
    placenta_previa: int = Field(..., ge=0, le=1)
    polyhydramnios: int = Field(..., ge=0, le=1)
    uterine_fibroids: int = Field(..., ge=0, le=1)
    
    # Labor characteristics
    labor_duration_hours: float = Field(..., ge=0, le=72)
    placenta_delivery_time_min: float = Field(..., ge=0, le=120)
    delivery_method: str = Field(..., pattern="^(Vaginal|C-Section|Assisted)$")
    baby_weight_kg: float = Field(..., ge=0.5, le=6.0)
    
    # Laboratory values
    hemoglobin_g_dl: float = Field(..., ge=5, le=20)
    hematocrit_percent: float = Field(..., ge=15, le=60)
    platelet_count_k_ul: int = Field(..., ge=50, le=600)
    wbc_count_k_ul: float = Field(..., ge=2, le=30)
    fibrinogen_mg_dl: int = Field(..., ge=100, le=800)
    pt_inr: float = Field(..., ge=0.5, le=3.0)
    
    # Medications
    oxytocin_administered: int = Field(..., ge=0, le=1)
    misoprostol_administered: int = Field(..., ge=0, le=1)
    magnesium_sulfate: int = Field(..., ge=0, le=1)
    
    # Vital signs time series
    vital_signs: List[VitalSigns]

class PredictionResponse(BaseModel):
    """Prediction API response"""
    patient_id: str
    risk_score: float = Field(..., description="Risk score 0-100")
    risk_level: str = Field(..., pattern="^(LOW|MODERATE|HIGH|CRITICAL)$")
    risk_category: str = Field(..., pattern="^(green|yellow|orange|red)$")
    prediction_time: str
    confidence: float = Field(..., ge=0, le=100)
    alert_status: str
    recommended_actions: List[str]
    clinical_indicators: Dict
    probability: Optional[float] = None

class SystemStatus(BaseModel):
    """System health status"""
    service: str
    version: str
    status: str
    model_loaded: bool
    timestamp: str
    uptime_seconds: Optional[float] = None

class ModelInfo(BaseModel):
    """Model metadata"""
    model_type: str
    n_estimators: Optional[int]
    training_date: str
    n_features: int
    auc_score: float
    top_features: List[Dict]