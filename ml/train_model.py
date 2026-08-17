"""
BirthGuard AI - Model Training Pipeline
Trains Random Forest ensemble for PPH prediction
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, roc_auc_score, 
                            confusion_matrix, roc_curve, precision_recall_curve)
import joblib
import json
from datetime import datetime
import sys
import os

# Resolve paths relative to this file so the project runs from any location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')

sys.path.insert(0, BASE_DIR)
from feature_engineering import FeatureEngineer

class PPHPredictor:
    """
    Main model class for PPH prediction
    """
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_engineer = FeatureEngineer()
        self.feature_names = []
        self.metadata = {}
        
    def load_data(self):
        """Load patient and vital signs data"""
        print("Loading datasets...")
        
        patients_df = pd.read_csv(os.path.join(DATA_DIR, 'patients_master.csv'))
        vitals_df = pd.read_csv(os.path.join(DATA_DIR, 'vital_signs_timeseries.csv'))
        
        print(f"  Patients: {len(patients_df):,}")
        print(f"  Vital signs records: {len(vitals_df):,}")
        
        return patients_df, vitals_df
    
    def engineer_features(self, patients_df, vitals_df):
        """Engineer features using FeatureEngineer"""
        print("\nEngineering features...")
        
        # Get patients with vital signs
        patients_with_vitals = patients_df[
            patients_df['patient_id'].isin(vitals_df['patient_id'].unique())
        ]
        
        print(f"  Patients with vital signs: {len(patients_with_vitals)}")
        
        features_df = self.feature_engineer.prepare_training_data(
            patients_with_vitals, vitals_df
        )
        
        self.feature_names = self.feature_engineer.get_feature_names()
        
        print(f"  Features engineered: {len(self.feature_names)}")
        print(f"  Total samples: {len(features_df)}")
        print(f"  PPH cases: {features_df['pph_occurred'].sum()}")
        print(f"  Normal cases: {(~features_df['pph_occurred'].astype(bool)).sum()}")
        
        return features_df
    
    def prepare_train_test(self, features_df, test_size=0.2):
        """Prepare train/test splits"""
        print("\nPreparing train/test splits...")
        
        X = features_df[self.feature_names]
        y = features_df['pph_occurred']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=42, 
            stratify=y
        )
        
        print(f"  Training samples: {len(X_train)} (PPH: {y_train.sum()})")
        print(f"  Test samples: {len(X_test)} (PPH: {y_test.sum()})")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test):
        """Standardize features"""
        print("\nScaling features...")
        
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print("  Scaler fitted")
        
        return X_train_scaled, X_test_scaled
    
    def train_model(self, X_train, y_train):
        """Train Random Forest model"""
        print("\nTraining Random Forest Classifier...")
        print("  Parameters:")
        print("    - n_estimators: 200")
        print("    - max_depth: 15")
        print("    - min_samples_split: 5")
        print("    - min_samples_leaf: 2")
        print("    - class_weight: balanced")
        print("    - random_state: 42")
        
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
        
        self.model.fit(X_train, y_train)
        print("  Model trained successfully")
        
        return self.model
    
    def evaluate_model(self, X_test, y_test):
        """Comprehensive model evaluation"""
        print("\n" + "="*70)
        print("MODEL EVALUATION")
        print("="*70)
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Metrics
        auc_score = roc_auc_score(y_test, y_pred_proba)
        cm = confusion_matrix(y_test, y_pred)
        
        # Classification report
        report = classification_report(y_test, y_pred, 
                                      target_names=['Normal', 'PPH'],
                                      output_dict=True)
        
        print(f"\nROC-AUC Score: {auc_score:.4f}")
        
        print("\nConfusion Matrix:")
        print(f"                Predicted Negative  Predicted Positive")
        print(f"Actual Negative       {cm[0][0]:6d}              {cm[0][1]:6d}")
        print(f"Actual Positive       {cm[1][0]:6d}              {cm[1][1]:6d}")
        
        print("\nClassification Metrics:")
        print(f"  Normal Class:")
        print(f"    - Precision: {report['Normal']['precision']:.4f}")
        print(f"    - Recall:    {report['Normal']['recall']:.4f}")
        print(f"    - F1-Score:  {report['Normal']['f1-score']:.4f}")
        print(f"  PPH Class:")
        print(f"    - Precision: {report['PPH']['precision']:.4f}")
        print(f"    - Recall:    {report['PPH']['recall']:.4f}")
        print(f"    - F1-Score:  {report['PPH']['f1-score']:.4f}")
        print(f"  Overall Accuracy: {report['accuracy']:.4f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 15 Most Important Features:")
        print(feature_importance.head(15).to_string(index=False))
        
        return {
            'auc_score': auc_score,
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'feature_importance': feature_importance.head(20).to_dict('records')
        }
    
    def save_model(self, eval_results):
        """Save model, scaler, and metadata"""
        print("\n" + "="*70)
        print("SAVING MODEL ARTIFACTS")
        print("="*70)
        
        # Save model
        model_path = os.path.join(BASE_DIR, 'pph_predictor_model.pkl')
        joblib.dump(self.model, model_path)
        print(f"  Model saved: {model_path}")
        
        # Save scaler
        scaler_path = os.path.join(BASE_DIR, 'feature_scaler.pkl')
        joblib.dump(self.scaler, scaler_path)
        print(f"  Scaler saved: {scaler_path}")
        
        # Save metadata
        self.metadata = {
            'model_type': 'RandomForestClassifier',
            'n_estimators': 200,
            'training_date': datetime.now().isoformat(),
            'feature_names': self.feature_names,
            'n_features': len(self.feature_names),
            'auc_score': float(eval_results['auc_score']),
            'confusion_matrix': eval_results['confusion_matrix'],
            'classification_report': eval_results['classification_report'],
            'top_features': eval_results['feature_importance'][:10]
        }
        
        metadata_path = os.path.join(BASE_DIR, 'model_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
        print(f"  Metadata saved: {metadata_path}")
        
        print("\n" + "="*70)
        print("MODEL TRAINING COMPLETE!")
        print("="*70)
        
    def train_pipeline(self):
        """Complete training pipeline"""
        print("="*70)
        print("BIRTHGUARD AI - MODEL TRAINING PIPELINE")
        print("="*70)
        
        # Load data
        patients_df, vitals_df = self.load_data()
        
        # Engineer features
        features_df = self.engineer_features(patients_df, vitals_df)
        
        # Prepare splits
        X_train, X_test, y_train, y_test = self.prepare_train_test(features_df)
        
        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        # Train model
        self.train_model(X_train_scaled, y_train)
        
        # Evaluate
        eval_results = self.evaluate_model(X_test_scaled, y_test)
        
        # Save
        self.save_model(eval_results)
        
        return self.model, self.scaler, self.metadata

def main():
    predictor = PPHPredictor()
    predictor.train_pipeline()

if __name__ == "__main__":
    main()