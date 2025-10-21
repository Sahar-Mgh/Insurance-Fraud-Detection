"""
Insurance Claims Fraud Detection System
========================================

A machine learning system to detect potentially fraudulent insurance claims

This system uses multiple features including claim amount, claim frequency,
time patterns, and claimant behavior to identify suspicious claims.

Author: Sahar Maghsoudi
Date: October 2025
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
from datetime import datetime, timedelta
import json


class InsuranceFraudDetector:
    """
    A fraud detection system for insurance claims.
    
    This class uses machine learning to identify potentially fraudulent claims
    based on various features like claim amount, frequency, and patterns.
    """
    
    def __init__(self):
        """Initialize the fraud detector with default models."""
        # Main classifier for supervised learning
        self.classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42
        )
        
        # Anomaly detector for unsupervised pattern detection
        self.anomaly_detector = IsolationForest(
            contamination=0.1,  # Expect ~10% fraud rate
            random_state=42
        )
        
        # Scaler to normalize features
        self.scaler = StandardScaler()
        
        # Track if model is trained
        self.is_trained = False
    
    def generate_sample_data(self, n_samples=1000):
        """
        Generate synthetic insurance claims data for demonstration.
        
        Parameters:
        -----------
        n_samples : int
            Number of sample claims to generate
        
        Returns:
        --------
        pd.DataFrame
            Synthetic claims data with features and fraud labels
        """
        np.random.seed(42)
        
        # Generate normal claims (90% of data)
        n_normal = int(n_samples * 0.9)
        normal_claims = {
            'claim_amount': np.random.normal(5000, 2000, n_normal).clip(500, 15000),
            'claim_frequency': np.random.poisson(1, n_normal).clip(0, 5),
            'days_since_policy': np.random.normal(365, 180, n_normal).clip(30, 1095),
            'claimant_age': np.random.normal(45, 15, n_normal).clip(18, 85),
            'policy_premium': np.random.normal(1200, 400, n_normal).clip(300, 3000),
            'claim_hour': np.random.randint(6, 22, n_normal),  # Normal business hours
            'previous_claims': np.random.poisson(0.5, n_normal).clip(0, 3),
            'claim_type': np.random.choice(['auto', 'home', 'health', 'life'], n_normal),
            'is_fraud': 0
        }
        
        # Generate fraudulent claims (10% of data)
        n_fraud = n_samples - n_normal
        fraud_claims = {
            'claim_amount': np.random.normal(12000, 3000, n_fraud).clip(8000, 25000),  # Higher amounts
            'claim_frequency': np.random.poisson(3, n_fraud).clip(2, 10),  # More frequent
            'days_since_policy': np.random.normal(60, 30, n_fraud).clip(1, 180),  # Soon after policy
            'claimant_age': np.random.normal(35, 12, n_fraud).clip(20, 70),
            'policy_premium': np.random.normal(800, 300, n_fraud).clip(200, 1500),  # Lower premiums
            'claim_hour': np.random.choice([0, 1, 2, 23, 22], n_fraud),  # Odd hours
            'previous_claims': np.random.poisson(2, n_fraud).clip(1, 8),  # More claims history
            'claim_type': np.random.choice(['auto', 'home', 'health', 'life'], n_fraud),
            'is_fraud': 1
        }
        
        # Combine datasets
        df_normal = pd.DataFrame(normal_claims)
        df_fraud = pd.DataFrame(fraud_claims)
        df = pd.concat([df_normal, df_fraud], ignore_index=True)
        
        # Shuffle the data
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        return df
    
    def engineer_features(self, df):
        """
        Create additional features from raw data.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Raw claims data
        
        Returns:
        --------
        pd.DataFrame
            Data with engineered features
        """
        df = df.copy()
        
        # Feature 1: Claim to premium ratio (high ratio = suspicious)
        df['claim_to_premium_ratio'] = df['claim_amount'] / df['policy_premium']
        
        # Feature 2: Claims per year rate
        df['annual_claim_rate'] = df['claim_frequency'] / (df['days_since_policy'] / 365)
        
        # Feature 3: Is claim filed at unusual hour? (0=normal, 1=unusual)
        df['unusual_hour'] = ((df['claim_hour'] < 6) | (df['claim_hour'] > 20)).astype(int)
        
        # Feature 4: Is claimant young? (higher risk profile)
        df['is_young_claimant'] = (df['claimant_age'] < 30).astype(int)
        
        # Feature 5: Early claim (filed soon after policy start)
        df['early_claim'] = (df['days_since_policy'] < 90).astype(int)
        
        return df
    
    def prepare_features(self, df):
        """
        Prepare feature matrix for model training/prediction.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Claims data with all features
        
        Returns:
        --------
        np.array
            Feature matrix ready for ML models
        """
        # Select numerical features for modeling
        feature_cols = [
            'claim_amount', 'claim_frequency', 'days_since_policy',
            'claimant_age', 'policy_premium', 'claim_hour', 'previous_claims',
            'claim_to_premium_ratio', 'annual_claim_rate', 'unusual_hour',
            'is_young_claimant', 'early_claim'
        ]
        
        return df[feature_cols].values
    
    def train(self, df):
        """
        Train the fraud detection models.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Training data with 'is_fraud' labels
        
        Returns:
        --------
        dict
            Training metrics and performance scores
        """
        # Engineer features
        df = self.engineer_features(df)
        
        # Prepare features and labels
        X = self.prepare_features(df)
        y = df['is_fraud'].values
        
        # Split data into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train supervised classifier
        self.classifier.fit(X_train_scaled, y_train)
        
        # Train anomaly detector (unsupervised)
        self.anomaly_detector.fit(X_train_scaled)
        
        # Make predictions
        y_pred = self.classifier.predict(X_test_scaled)
        y_pred_proba = self.classifier.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': float(np.mean(y_pred == y_test)),
            'roc_auc': float(roc_auc_score(y_test, y_pred_proba)),
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'cross_val_score': float(np.mean(cross_val_score(
                self.classifier, X_train_scaled, y_train, cv=5
            )))
        }
        
        self.is_trained = True
        
        return metrics
    
    def predict(self, claim_data):
        """
        Predict if a claim is fraudulent.
        
        Parameters:
        -----------
        claim_data : dict
            Dictionary containing claim features
        
        Returns:
        --------
        dict
            Prediction results with fraud probability and risk level
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions!")
        
        # Convert to DataFrame
        df = pd.DataFrame([claim_data])
        
        # Engineer features
        df = self.engineer_features(df)
        
        # Prepare features
        X = self.prepare_features(df)
        X_scaled = self.scaler.transform(X)
        
        # Get predictions from both models
        fraud_probability = float(self.classifier.predict_proba(X_scaled)[0, 1])
        anomaly_score = self.anomaly_detector.decision_function(X_scaled)[0]
        
        # Determine risk level based on probability
        if fraud_probability >= 0.7:
            risk_level = "HIGH"
        elif fraud_probability >= 0.4:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        # Combine both scores for final assessment
        is_fraud = fraud_probability > 0.5 or anomaly_score < -0.5
        
        return {
            'is_fraud': bool(is_fraud),
            'fraud_probability': round(fraud_probability * 100, 2),
            'risk_level': risk_level,
            'anomaly_score': float(anomaly_score),
            'recommendation': self._get_recommendation(risk_level, fraud_probability)
        }
    
    def _get_recommendation(self, risk_level, probability):
        """Generate human-readable recommendation based on risk level."""
        if risk_level == "HIGH":
            return "URGENT: Flag for immediate investigation by fraud team"
        elif risk_level == "MEDIUM":
            return "Review claim details and request additional documentation"
        else:
            return "Proceed with standard claim processing"
    
    def save_model(self, filepath='fraud_detector_model.pkl'):
        """Save trained model to disk."""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model!")
        
        model_data = {
            'classifier': self.classifier,
            'anomaly_detector': self.anomaly_detector,
            'scaler': self.scaler
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='fraud_detector_model.pkl'):
        """Load trained model from disk."""
        model_data = joblib.load(filepath)
        self.classifier = model_data['classifier']
        self.anomaly_detector = model_data['anomaly_detector']
        self.scaler = model_data['scaler']
        self.is_trained = True
        print(f"Model loaded from {filepath}")


def main():
    """
    Main function to demonstrate the fraud detection system.
    """
    print("=" * 70)
    print("Insurance Claims Fraud Detection System")
    print("=" * 70)
    print()
    
    # Initialize detector
    detector = InsuranceFraudDetector()
    
    # Generate sample data
    print("[INFO] Generating sample insurance claims data...")
    data = detector.generate_sample_data(n_samples=1000)
    print(f"   Generated {len(data)} claims ({data['is_fraud'].sum()} fraudulent)")
    print()
    
    # Train the model
    print("[INFO] Training fraud detection models...")
    metrics = detector.train(data)
    print()
    print("[RESULTS] Model Performance:")
    print(f"   Accuracy: {metrics['accuracy']:.2%}")
    print(f"   ROC-AUC Score: {metrics['roc_auc']:.3f}")
    print(f"   Cross-Validation Score: {metrics['cross_val_score']:.2%}")
    print()
    print("Confusion Matrix:")
    print(f"   {metrics['confusion_matrix']}")
    print()
    
    # Test with sample claims
    print("[TEST] Testing Fraud Detection on Sample Claims:")
    print("-" * 70)
    
    # Test Case 1: Normal claim
    normal_claim = {
        'claim_amount': 4500,
        'claim_frequency': 1,
        'days_since_policy': 400,
        'claimant_age': 45,
        'policy_premium': 1200,
        'claim_hour': 14,
        'previous_claims': 0,
        'claim_type': 'auto'
    }
    
    result1 = detector.predict(normal_claim)
    print("\n[PASS] Test Case 1: Normal Claim")
    print(f"   Claim Amount: ${normal_claim['claim_amount']:,}")
    print(f"   Fraud Probability: {result1['fraud_probability']:.1f}%")
    print(f"   Risk Level: {result1['risk_level']}")
    print(f"   Recommendation: {result1['recommendation']}")
    
    # Test Case 2: Suspicious claim
    suspicious_claim = {
        'claim_amount': 15000,
        'claim_frequency': 4,
        'days_since_policy': 45,
        'claimant_age': 28,
        'policy_premium': 600,
        'claim_hour': 2,
        'previous_claims': 3,
        'claim_type': 'auto'
    }
    
    result2 = detector.predict(suspicious_claim)
    print("\n[WARNING] Test Case 2: Suspicious Claim")
    print(f"   Claim Amount: ${suspicious_claim['claim_amount']:,}")
    print(f"   Fraud Probability: {result2['fraud_probability']:.1f}%")
    print(f"   Risk Level: {result2['risk_level']}")
    print(f"   Recommendation: {result2['recommendation']}")
    
    print("\n" + "=" * 70)
    print("[SUCCESS] Fraud Detection System Ready for Production!")
    print("=" * 70)


if __name__ == "__main__":
    main()

