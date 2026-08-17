"""
BirthGuard AI - Feature Engineering Module
Transforms raw patient and vital signs data into ML-ready features
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict

class FeatureEngineer:
    """
    Engineeers 52 clinical features for PPH prediction
    """
    
    def __init__(self):
        self.feature_names = []
        
    def engineer_time_series_features(self, vitals_df: pd.DataFrame) -> Dict:
        """Extract temporal features from vital signs"""
        
        if len(vitals_df) == 0:
            return {}
        
        # Extract arrays
        hr = vitals_df['heart_rate'].values
        sbp = vitals_df['systolic_bp'].values
        dbp = vitals_df['diastolic_bp'].values
        map_vals = vitals_df['mean_arterial_pressure'].values
        spo2 = vitals_df['spo2'].values
        rr = vitals_df['respiratory_rate'].values
        temp = vitals_df['temperature_celsius'].values
        shock_idx = vitals_df['shock_index'].values
        
        features = {}
        
        # Heart Rate Features (8)
        features['hr_mean'] = np.mean(hr)
        features['hr_std'] = np.std(hr)
        features['hr_min'] = np.min(hr)
        features['hr_max'] = np.max(hr)
        features['hr_range'] = features['hr_max'] - features['hr_min']
        features['hr_trend'] = np.polyfit(range(len(hr)), hr, 1)[0] if len(hr) > 1 else 0
        features['hr_cv'] = (features['hr_std'] / features['hr_mean']) if features['hr_mean'] > 0 else 0
        features['hr_acceleration'] = np.diff(hr).mean() if len(hr) > 1 else 0
        
        # Blood Pressure Features (12)
        features['sbp_mean'] = np.mean(sbp)
        features['sbp_std'] = np.std(sbp)
        features['sbp_min'] = np.min(sbp)
        features['sbp_trend'] = np.polyfit(range(len(sbp)), sbp, 1)[0] if len(sbp) > 1 else 0
        
        features['dbp_mean'] = np.mean(dbp)
        features['dbp_std'] = np.std(dbp)
        features['dbp_trend'] = np.polyfit(range(len(dbp)), dbp, 1)[0] if len(dbp) > 1 else 0
        
        features['map_mean'] = np.mean(map_vals)
        features['map_min'] = np.min(map_vals)
        features['map_trend'] = np.polyfit(range(len(map_vals)), map_vals, 1)[0] if len(map_vals) > 1 else 0
        
        pulse_pressure = sbp - dbp
        features['pulse_pressure_mean'] = np.mean(pulse_pressure)
        features['pulse_pressure_std'] = np.std(pulse_pressure)
        
        # SpO2 Features (5)
        features['spo2_mean'] = np.mean(spo2)
        features['spo2_std'] = np.std(spo2)
        features['spo2_min'] = np.min(spo2)
        features['spo2_trend'] = np.polyfit(range(len(spo2)), spo2, 1)[0] if len(spo2) > 1 else 0
        features['spo2_below_95_pct'] = (spo2 < 95).sum() / len(spo2)
        
        # Respiratory Rate Features (4)
        features['rr_mean'] = np.mean(rr)
        features['rr_std'] = np.std(rr)
        features['rr_max'] = np.max(rr)
        features['rr_trend'] = np.polyfit(range(len(rr)), rr, 1)[0] if len(rr) > 1 else 0
        
        # Temperature Features (3)
        features['temp_mean'] = np.mean(temp)
        features['temp_max'] = np.max(temp)
        features['temp_trend'] = np.polyfit(range(len(temp)), temp, 1)[0] if len(temp) > 1 else 0
        
        # Shock Index Features (4)
        features['shock_index_mean'] = np.mean(shock_idx)
        features['shock_index_max'] = np.max(shock_idx)
        features['shock_index_trend'] = np.polyfit(range(len(shock_idx)), shock_idx, 1)[0] if len(shock_idx) > 1 else 0
        features['shock_index_above_09'] = (shock_idx > 0.9).sum() / len(shock_idx)
        
        # MEWS Score Components (3)
        features['hr_score'] = 1 if features['hr_mean'] > 100 else 0
        features['sbp_score'] = 1 if features['sbp_mean'] < 100 else 0
        features['rr_score'] = 1 if features['rr_mean'] > 20 else 0
        features['mews_score'] = features['hr_score'] + features['sbp_score'] + features['rr_score']
        
        return features
    
    def engineer_clinical_features(self, patient_row: pd.Series) -> Dict:
        """Extract clinical and demographic features"""
        
        features = {}
        
        # Demographics (3)
        features['age'] = patient_row['age']
        features['bmi'] = patient_row['bmi']
        features['gestational_age'] = patient_row['gestational_age_weeks']
        
        # Obstetric History (3)
        features['gravida'] = patient_row['gravida']
        features['para'] = patient_row['para']
        features['previous_pph'] = patient_row['previous_pph']
        
        # Risk Factors (7)
        features['anemia'] = patient_row['anemia']
        features['preeclampsia'] = patient_row['preeclampsia']
        features['gestational_diabetes'] = patient_row['gestational_diabetes']
        features['multiple_gestation'] = patient_row['multiple_gestation']
        features['placenta_previa'] = patient_row['placenta_previa']
        features['polyhydramnios'] = patient_row['polyhydramnios']
        features['uterine_fibroids'] = patient_row['uterine_fibroids']
        
        # Labor Characteristics (2)
        features['labor_duration'] = patient_row['labor_duration_hours']
        features['placenta_delivery_time'] = patient_row['placenta_delivery_time_min']
        
        # Delivery Method (2)
        features['delivery_csection'] = 1 if patient_row['delivery_method'] == 'C-Section' else 0
        features['delivery_assisted'] = 1 if patient_row['delivery_method'] == 'Assisted' else 0
        
        # Baby Factors (1)
        features['baby_weight'] = patient_row['baby_weight_kg']
        
        # Laboratory Values (6)
        features['hemoglobin'] = patient_row['hemoglobin_g_dl']
        features['hematocrit'] = patient_row['hematocrit_percent']
        features['platelet_count'] = patient_row['platelet_count_k_ul']
        features['wbc_count'] = patient_row['wbc_count_k_ul']
        features['fibrinogen'] = patient_row['fibrinogen_mg_dl']
        features['pt_inr'] = patient_row['pt_inr']
        
        # Medications (3)
        features['oxytocin'] = patient_row['oxytocin_administered']
        features['misoprostol'] = patient_row['misoprostol_administered']
        features['magnesium_sulfate'] = patient_row['magnesium_sulfate']
        
        return features
    
    def engineer_features(self, 
                         patient_row: pd.Series, 
                         vitals_df: pd.DataFrame) -> Dict:
        """
        Combine all features for a single patient
        Returns dict of 52+ features
        """
        
        features = {}
        
        # Time-series features (39)
        ts_features = self.engineer_time_series_features(vitals_df)
        features.update(ts_features)
        
        # Clinical features (31)
        clinical_features = self.engineer_clinical_features(patient_row)
        features.update(clinical_features)
        
        # Target
        features['pph_occurred'] = patient_row['pph_occurred']
        features['patient_id'] = patient_row['patient_id']
        
        return features
    
    def prepare_training_data(self, 
                             patients_df: pd.DataFrame,
                             vitals_df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features for all patients with vital signs
        """
        
        features_list = []
        
        for idx, patient_row in patients_df.iterrows():
            patient_id = patient_row['patient_id']
            patient_vitals = vitals_df[vitals_df['patient_id'] == patient_id]
            
            if len(patient_vitals) == 0:
                continue
            
            features = self.engineer_features(patient_row, patient_vitals)
            features_list.append(features)
        
        features_df = pd.DataFrame(features_list)
        
        # Store feature names
        self.feature_names = [col for col in features_df.columns 
                             if col not in ['pph_occurred', 'patient_id']]
        
        return features_df
    
    def get_feature_names(self) -> list:
        """Get list of feature names"""
        return self.feature_names