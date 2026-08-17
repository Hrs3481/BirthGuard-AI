"""
BirthGuard AI - Prediction Engine
Real-time PPH risk prediction from patient data
"""

import pandas as pd
import numpy as np
import joblib
import json
import sys
import os

# Resolve the ml/ directory relative to this file so imports work from any location
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_ML_DIR = os.path.normpath(os.path.join(_BASE_DIR, '..', '..', 'ml'))
sys.path.insert(0, _ML_DIR)
from feature_engineering import FeatureEngineer

class PredictionEngine:
    """
    Real-time prediction engine for PPH risk assessment
    """
    
    def __init__(self, model_path, scaler_path, metadata_path=None):
        """Initialize with trained model and scaler"""
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_engineer = FeatureEngineer()

        # NOTE: FeatureEngineer.feature_names is only populated during training
        # (prepare_training_data). At inference time we need to restore that
        # exact feature order from the saved model metadata, otherwise the
        # feature dataframe passed to the scaler is empty and transform() fails.
        if metadata_path is None:
            metadata_path = os.path.join(_ML_DIR, 'model_metadata.json')
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        self.feature_engineer.feature_names = metadata['feature_names']
        
    def calculate_risk_level(self, probability):
        """
        Determine risk level based on probability
        
        Returns:
            tuple: (level, color, status)
        """
        if probability < 0.15:
            return "LOW", "green", "Continue routine monitoring"
        elif probability < 0.40:
            return "MODERATE", "yellow", "Enhanced monitoring - Check vitals every 10 minutes"
        elif probability < 0.70:
            return "HIGH", "orange", "Alert provider - Prepare for intervention"
        else:
            return "CRITICAL", "red", "Immediate intervention required"
    
    def get_recommended_actions(self, risk_level):
        """Get clinical action recommendations based on risk level"""
        
        actions = {
            "CRITICAL": [
                "Activate hemorrhage protocol immediately",
                "Notify attending physician and OB team STAT",
                "Prepare for uterotonics administration (Oxytocin, Misoprostol)",
                "Type and cross-match 4 units packed RBCs urgently",
                "Establish second large-bore IV access (16-18G)",
                "Prepare operating room for potential surgical intervention",
                "Assemble hemorrhage cart at bedside",
                "Contact anesthesia for possible general anesthesia"
            ],
            "HIGH": [
                "Increase vital signs monitoring to every 5 minutes",
                "Notify charge nurse and attending physician",
                "Verify uterotonic medications at bedside",
                "Check IV access - ensure patent large-bore IV (18G minimum)",
                "Type and screen blood products (prepare 2 units PRBC)",
                "Review hemorrhage cart location and contents",
                "Perform thorough fundal assessment",
                "Document risk factors in medical record"
            ],
            "MODERATE": [
                "Increase monitoring frequency to every 10 minutes",
                "Perform fundal massage and assess uterine tone",
                "Assess lochia quantity and pad count",
                "Ensure uterotonic medications readily available",
                "Document vital sign trends",
                "Notify provider of elevated risk status",
                "Maintain adequate IV access"
            ],
            "LOW": [
                "Continue routine postpartum monitoring",
                "Standard vital signs every 15 minutes for first hour",
                "Routine fundal checks every 15 minutes",
                "Continue standard postpartum care protocols"
            ]
        }
        
        return actions.get(risk_level, actions["LOW"])
    
    def predict(self, patient_data, vital_signs):
        """
        Make PPH risk prediction
        
        Args:
            patient_data: dict with patient demographics and clinical data
            vital_signs: list of dicts with vital signs readings
            
        Returns:
            dict with prediction results
        """
        
        # Convert to DataFrames
        patient_df = pd.DataFrame([patient_data])
        vitals_df = pd.DataFrame(vital_signs)
        
        # Engineer features
        features = self.feature_engineer.engineer_features(patient_df.iloc[0], vitals_df)
        
        # Remove non-feature columns
        feature_values = {k: v for k, v in features.items() 
                         if k not in ['pph_occurred', 'patient_id']}
        
        # Create feature array in correct order
        X = pd.DataFrame([feature_values])[self.feature_engineer.feature_names]
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Make prediction
        probability = self.model.predict_proba(X_scaled)[0][1]
        prediction = self.model.predict(X_scaled)[0]
        
        # Calculate risk level
        risk_level, color, status = self.calculate_risk_level(probability)
        
        # Get actions
        actions = self.get_recommended_actions(risk_level)
        
        # Extract clinical indicators
        indicators = {
            'shock_index_mean': feature_values.get('shock_index_mean', 0),
            'hr_trend': feature_values.get('hr_trend', 0),
            'sbp_trend': feature_values.get('sbp_trend', 0),
            'spo2_trend': feature_values.get('spo2_trend', 0),
            'map_mean': feature_values.get('map_mean', 0),
            'mews_score': feature_values.get('mews_score', 0),
            'current_hr': vital_signs[-1]['heart_rate'] if vital_signs else 0,
            'current_sbp': vital_signs[-1]['systolic_bp'] if vital_signs else 0,
            'current_dbp': vital_signs[-1]['diastolic_bp'] if vital_signs else 0,
        }
        
        return {
            'probability': float(probability),
            'risk_score': round(probability * 100, 2),
            'prediction': int(prediction),
            'risk_level': risk_level,
            'risk_category': color,
            'alert_status': status,
            'recommended_actions': actions,
            'clinical_indicators': indicators,
            'confidence': round((1 - abs(0.5 - probability) * 2) * 100, 2)
        }