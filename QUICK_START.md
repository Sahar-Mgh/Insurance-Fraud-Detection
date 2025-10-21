# 🚀 Quick Start Guide

Get started with the Insurance Fraud Detection System in 5 minutes!

## Step 1: Install Dependencies

```bash
# Install required packages
pip install -r requirements.txt
```

## Step 2: Run the Demo

```bash
# Run the main fraud detection demo
python fraud_detector.py
```

You should see output like this:

```
======================================================================
Insurance Claims Fraud Detection System
======================================================================

[INFO] Generating sample insurance claims data...
   Generated 1000 claims (100 fraudulent)

[INFO] Training fraud detection models...

[RESULTS] Model Performance:
   Accuracy: 95.50%
   ROC-AUC Score: 0.984
   Cross-Validation Score: 94.80%
```

## Step 3: Try the Examples

```bash
# Run interactive examples
python test_examples.py
```

This will show you 4 different use cases:
1. Basic usage
2. Multiple claims analysis
3. Save/load models
4. Understanding fraud indicators

## Step 4: Use in Your Own Code

```python
from fraud_detector import InsuranceFraudDetector

# Create and train detector
detector = InsuranceFraudDetector()
data = detector.generate_sample_data(n_samples=1000)
detector.train(data)

# Analyze a claim
claim = {
    'claim_amount': 8500,
    'claim_frequency': 2,
    'days_since_policy': 60,
    'claimant_age': 32,
    'policy_premium': 800,
    'claim_hour': 23,
    'previous_claims': 2,
    'claim_type': 'auto'
}

result = detector.predict(claim)
print(f"Fraud Probability: {result['fraud_probability']}%")
print(f"Risk Level: {result['risk_level']}")
```

## Understanding the Output

### Risk Levels
- **LOW** (<40% probability): Process normally
- **MEDIUM** (40-69%): Request additional documentation
- **HIGH** (≥70%): Flag for immediate investigation

### Key Metrics
- **Accuracy**: Overall correct predictions
- **ROC-AUC**: Model's discrimination ability (higher is better)
- **Cross-Validation**: Consistency across different data splits

## Next Steps

📖 Read [README.md](README.md) for complete documentation

📚 Read [HOW_I_DID_IT.md](HOW_I_DID_IT.md) for technical deep-dive

🧪 Explore [test_examples.py](test_examples.py) for more use cases

## Common Issues

### Issue: Import errors
**Solution**: Make sure you installed requirements: `pip install -r requirements.txt`

### Issue: Unicode/emoji errors on Windows
**Solution**: Already fixed! The code uses plain text labels instead of emojis.

### Issue: Low accuracy
**Solution**: Increase sample size: `detector.generate_sample_data(n_samples=5000)`

## Questions?

This is a portfolio demonstration project. For production use, you would:
- Train on real historical claims data
- Integrate with your claims processing system
- Set up monitoring and retraining pipelines
- Add explainability features (SHAP values)

---

**Created by**: Sahar Maghsoudi  
**Project**: Insurance Fraud Detection
**Date**: October 2025

