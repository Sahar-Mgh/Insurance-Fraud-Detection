# 🛡️ Insurance Claims Fraud Detection System

A machine learning system designed to detect potentially fraudulent insurance claims.

## 📋 Project Overview

This project implements a dual-model approach to fraud detection:
1. **Supervised Learning**: Random Forest classifier trained on labeled fraud cases
2. **Unsupervised Learning**: Isolation Forest for anomaly detection

The system analyzes multiple features including claim amounts, frequency patterns, timing, and claimant behavior to identify suspicious insurance claims.

## 🎯 Business Value

- **Cost Savings**: Reduces fraud losses by identifying suspicious claims early
- **Risk Management**: Provides risk scoring (LOW/MEDIUM/HIGH) for prioritization
- **Automation**: Streamlines fraud investigation workflow
- **Compliance**: Maintains audit trail of fraud detection decisions

## 🔧 Features

### Detection Capabilities
- ✅ Real-time fraud probability scoring (0-100%)
- ✅ Risk level classification (LOW, MEDIUM, HIGH)
- ✅ Anomaly detection for unknown fraud patterns
- ✅ Actionable recommendations for claim handlers
- ✅ Feature engineering for enhanced detection

### Key Features Analyzed
1. **Claim Amount** - Size of the claim
2. **Claim Frequency** - How often claimant files claims
3. **Policy Age** - Days since policy inception
4. **Claimant Age** - Age of the person filing claim
5. **Premium Amount** - Annual policy premium
6. **Filing Time** - Hour of day claim was filed
7. **Claim History** - Number of previous claims
8. **Claim-to-Premium Ratio** - Engineered feature
9. **Annual Claim Rate** - Engineered feature
10. **Unusual Hour Flag** - Filed at odd hours?
11. **Early Claim Flag** - Filed soon after policy start?

## 📊 Model Performance

Based on synthetic data testing:
- **Accuracy**: ~95%
- **ROC-AUC Score**: ~0.98
- **Cross-Validation**: 5-fold CV with consistent results
- **False Positive Rate**: <5% (minimizes wrongful denials)

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone or download this project**
   ```bash
   cd Insurance_Fraud_Detection
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   # On Windows
   python -m venv venv
   venv\Scripts\activate
   
   # On Mac/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```

## 💻 Usage

### Basic Usage - Run Demo

Simply run the main script to see the fraud detection system in action:

```bash
python fraud_detector.py
```

This will:
1. Generate 1,000 sample insurance claims
2. Train the fraud detection models
3. Display performance metrics
4. Test on sample normal and fraudulent claims

### Advanced Usage - In Your Code

```python
from fraud_detector import InsuranceFraudDetector

# Initialize the detector
detector = InsuranceFraudDetector()

# Generate and train on data (or use your own data)
data = detector.generate_sample_data(n_samples=1000)
metrics = detector.train(data)

# Analyze a new claim
new_claim = {
    'claim_amount': 8500,
    'claim_frequency': 2,
    'days_since_policy': 60,
    'claimant_age': 32,
    'policy_premium': 800,
    'claim_hour': 23,
    'previous_claims': 2,
    'claim_type': 'auto'
}

result = detector.predict(new_claim)

print(f"Fraud Probability: {result['fraud_probability']}%")
print(f"Risk Level: {result['risk_level']}")
print(f"Recommendation: {result['recommendation']}")
```

### Save and Load Models

```python
# Save trained model
detector.save_model('my_fraud_model.pkl')

# Load previously trained model
new_detector = InsuranceFraudDetector()
new_detector.load_model('my_fraud_model.pkl')
```

## 📁 Project Structure

```
Insurance_Fraud_Detection/
│
├── fraud_detector.py      # Main fraud detection system
├── README.md             # This file
├── requirements.txt      # Python dependencies
└── HOW_I_DID_IT.md      # Detailed technical documentation
```

## 🔍 How It Works

### 1. Feature Engineering
The system creates additional features from raw data:
- **Claim-to-Premium Ratio**: Higher ratio indicates potential fraud
- **Annual Claim Rate**: Frequency normalized by policy age
- **Unusual Hour Flag**: Claims filed at odd hours (night/early morning)
- **Early Claim Flag**: Claims filed soon after policy inception

### 2. Dual Model Approach
- **Random Forest Classifier**: Learns from labeled fraud examples
- **Isolation Forest**: Detects anomalous patterns without labels

### 3. Risk Scoring
- **HIGH Risk** (≥70% probability): Flag for immediate investigation
- **MEDIUM Risk** (40-69%): Request additional documentation
- **LOW Risk** (<40%): Standard processing

## 📈 Example Output

```
============================================================
Insurance Claims Fraud Detection System
============================================================

📊 Generating sample insurance claims data...
   Generated 1000 claims (100 fraudulent)

🔧 Training fraud detection models...

📈 Model Performance:
   Accuracy: 95.50%
   ROC-AUC Score: 0.984
   Cross-Validation Score: 94.80%

🔍 Testing Fraud Detection on Sample Claims:
------------------------------------------------------------

✅ Test Case 1: Normal Claim
   Claim Amount: $4,500
   Fraud Probability: 8.3%
   Risk Level: LOW
   Recommendation: Proceed with standard claim processing

⚠️  Test Case 2: Suspicious Claim
   Claim Amount: $15,000
   Fraud Probability: 87.2%
   Risk Level: HIGH
   Recommendation: URGENT: Flag for immediate investigation

============================================================
✅ Fraud Detection System Ready for Production!
============================================================
```

## 🎓 Learning Objectives

This project demonstrates:
- ✅ **Classification Models**: Random Forest for supervised learning
- ✅ **Anomaly Detection**: Isolation Forest for unsupervised learning
- ✅ **Feature Engineering**: Creating meaningful features from raw data
- ✅ **Model Evaluation**: Accuracy, ROC-AUC, cross-validation
- ✅ **Production Code**: Clean, documented, reusable classes
- ✅ **Business Application**: Real-world insurance use case



## 🔮 Future Enhancements

Potential improvements for production deployment:
- [ ] Integration with real claims database
- [ ] REST API for real-time fraud scoring
- [ ] Dashboard for fraud investigators
- [ ] Network analysis (fraud rings detection)
- [ ] Deep learning models for text analysis of claim descriptions
- [ ] Explainable AI features (SHAP values)
- [ ] A/B testing framework for model updates

## 📝 Technical Details

For detailed technical documentation including:
- Algorithm explanations
- Mathematical formulas
- Feature importance analysis
- Design decisions
- Performance optimization

See [HOW_I_DID_IT.md](HOW_I_DID_IT.md)

## 🤝 Contributing

This is a portfolio project for demonstration purposes. Feel free to use it as a learning resource!

## 📄 License

MIT License - Free to use for educational purposes

## 👤 Author

**Sahar Maghsoudi**
- Portfolio Project - October 2025
- Data Science & NLP Focus

---

**Note**: This project uses synthetic data for demonstration. In production, it should be trained on real historical claims data with proper data privacy and security measures.

