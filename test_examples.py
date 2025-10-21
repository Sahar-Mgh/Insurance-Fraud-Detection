"""
Test Examples for Insurance Fraud Detection System
===================================================

This file contains simple examples showing how to use the fraud detector
for analyzing insurance claims. Perfect for beginners!

Author: Sahar Maghsoudi
"""

from fraud_detector import InsuranceFraudDetector


def example_1_basic_usage():
    """
    Example 1: Basic usage - Train and predict
    
    This shows the simplest way to use the fraud detector.
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Usage")
    print("="*70)
    
    # Step 1: Create a detector
    detector = InsuranceFraudDetector()
    
    # Step 2: Generate sample data (in real use, you'd load your own data)
    data = detector.generate_sample_data(n_samples=500)
    print(f"Generated {len(data)} sample claims")
    
    # Step 3: Train the models
    metrics = detector.train(data)
    print(f"Training complete! Accuracy: {metrics['accuracy']:.2%}")
    
    # Step 4: Test on a new claim
    test_claim = {
        'claim_amount': 3000,
        'claim_frequency': 1,
        'days_since_policy': 200,
        'claimant_age': 50,
        'policy_premium': 1500,
        'claim_hour': 10,
        'previous_claims': 0,
        'claim_type': 'auto'
    }
    
    result = detector.predict(test_claim)
    print(f"\nClaim Analysis:")
    print(f"  - Fraud Probability: {result['fraud_probability']:.1f}%")
    print(f"  - Risk Level: {result['risk_level']}")
    print(f"  - Action: {result['recommendation']}")


def example_2_multiple_claims():
    """
    Example 2: Analyzing multiple claims at once
    
    This shows how to score a batch of claims.
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: Multiple Claims Analysis")
    print("="*70)
    
    # Initialize and train
    detector = InsuranceFraudDetector()
    data = detector.generate_sample_data(n_samples=1000)
    detector.train(data)
    print("Model trained successfully!")
    
    # Define multiple claims to check
    claims_to_check = [
        {
            'name': 'Claim A - Normal',
            'claim_amount': 2500,
            'claim_frequency': 1,
            'days_since_policy': 500,
            'claimant_age': 40,
            'policy_premium': 1200,
            'claim_hour': 14,
            'previous_claims': 0,
            'claim_type': 'auto'
        },
        {
            'name': 'Claim B - Suspicious',
            'claim_amount': 18000,
            'claim_frequency': 5,
            'days_since_policy': 30,
            'claimant_age': 25,
            'policy_premium': 500,
            'claim_hour': 3,
            'previous_claims': 4,
            'claim_type': 'auto'
        },
        {
            'name': 'Claim C - Medium Risk',
            'claim_amount': 8000,
            'claim_frequency': 2,
            'days_since_policy': 150,
            'claimant_age': 35,
            'policy_premium': 900,
            'claim_hour': 9,
            'previous_claims': 1,
            'claim_type': 'home'
        }
    ]
    
    # Analyze each claim
    print("\nAnalyzing claims:")
    print("-" * 70)
    
    for claim in claims_to_check:
        name = claim.pop('name')  # Remove name before prediction
        result = detector.predict(claim)
        
        print(f"\n{name}:")
        print(f"  Amount: ${claim['claim_amount']:,}")
        print(f"  Fraud Probability: {result['fraud_probability']:.1f}%")
        print(f"  Risk: {result['risk_level']}")


def example_3_save_and_load():
    """
    Example 3: Save trained model and load it later
    
    This is useful for production - train once, use many times.
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: Save and Load Model")
    print("="*70)
    
    # Train and save
    print("Step 1: Training model...")
    detector1 = InsuranceFraudDetector()
    data = detector1.generate_sample_data(n_samples=800)
    detector1.train(data)
    detector1.save_model('my_fraud_model.pkl')
    print("Model saved to 'my_fraud_model.pkl'")
    
    # Load and use
    print("\nStep 2: Loading saved model...")
    detector2 = InsuranceFraudDetector()
    detector2.load_model('my_fraud_model.pkl')
    print("Model loaded successfully!")
    
    # Make a prediction with loaded model
    print("\nStep 3: Using loaded model to predict...")
    test_claim = {
        'claim_amount': 12000,
        'claim_frequency': 3,
        'days_since_policy': 60,
        'claimant_age': 30,
        'policy_premium': 700,
        'claim_hour': 22,
        'previous_claims': 2,
        'claim_type': 'health'
    }
    
    result = detector2.predict(test_claim)
    print(f"  Fraud Probability: {result['fraud_probability']:.1f}%")
    print(f"  Risk Level: {result['risk_level']}")


def example_4_understanding_features():
    """
    Example 4: Understanding what makes a claim suspicious
    
    This compares normal vs suspicious claim features side-by-side.
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: Understanding Fraud Indicators")
    print("="*70)
    
    detector = InsuranceFraudDetector()
    data = detector.generate_sample_data(n_samples=1000)
    detector.train(data)
    
    # Normal claim characteristics
    normal = {
        'claim_amount': 4000,        # Reasonable amount
        'claim_frequency': 1,         # First claim
        'days_since_policy': 400,    # Policy is older (established)
        'claimant_age': 45,          # Middle-aged
        'policy_premium': 1200,      # Standard premium
        'claim_hour': 14,            # 2 PM (business hours)
        'previous_claims': 0,        # No history
        'claim_type': 'auto'
    }
    
    # Suspicious claim characteristics
    suspicious = {
        'claim_amount': 20000,       # Very high amount!
        'claim_frequency': 6,         # Many claims!
        'days_since_policy': 20,     # Brand new policy!
        'claimant_age': 22,          # Young claimant
        'policy_premium': 400,       # Low premium!
        'claim_hour': 2,             # 2 AM (odd time!)
        'previous_claims': 5,        # Lots of history!
        'claim_type': 'auto'
    }
    
    result_normal = detector.predict(normal)
    result_suspicious = detector.predict(suspicious)
    
    print("\nComparison:")
    print("-" * 70)
    print(f"{'Feature':<25} {'Normal Claim':<20} {'Suspicious Claim':<20}")
    print("-" * 70)
    print(f"{'Claim Amount':<25} ${normal['claim_amount']:<19,} ${suspicious['claim_amount']:<19,}")
    print(f"{'Claim Frequency':<25} {normal['claim_frequency']:<20} {suspicious['claim_frequency']:<20}")
    print(f"{'Days Since Policy':<25} {normal['days_since_policy']:<20} {suspicious['days_since_policy']:<20}")
    print(f"{'Claimant Age':<25} {normal['claimant_age']:<20} {suspicious['claimant_age']:<20}")
    print(f"{'Policy Premium':<25} ${normal['policy_premium']:<19} ${suspicious['policy_premium']:<19}")
    print(f"{'Claim Hour':<25} {normal['claim_hour']:<20} {suspicious['claim_hour']:<20}")
    print(f"{'Previous Claims':<25} {normal['previous_claims']:<20} {suspicious['previous_claims']:<20}")
    print("-" * 70)
    print(f"{'FRAUD PROBABILITY':<25} {result_normal['fraud_probability']:<19.1f}% {result_suspicious['fraud_probability']:<19.1f}%")
    print(f"{'RISK LEVEL':<25} {result_normal['risk_level']:<20} {result_suspicious['risk_level']:<20}")
    print("-" * 70)
    
    print("\nKey Fraud Indicators:")
    print("  - High claim amount relative to premium (claim-to-premium ratio)")
    print("  - Many claims in short time (high claim frequency)")
    print("  - Claim filed soon after policy start (early claim)")
    print("  - Filed at unusual hours (night/early morning)")
    print("  - Multiple previous claims (claim history)")


def main():
    """
    Run all examples to demonstrate the fraud detection system.
    
    These examples show different ways to use the system, from basic
    predictions to advanced batch processing and model persistence.
    """
    print("\n" + "="*70)
    print("Insurance Fraud Detection - Test Examples")
    print("="*70)
    print("\nThis file demonstrates how to use the fraud detection system.")
    print("Each example shows a different use case.")
    
    # Run all examples
    example_1_basic_usage()
    example_2_multiple_claims()
    example_3_save_and_load()
    example_4_understanding_features()
    
    print("\n" + "="*70)
    print("All examples completed successfully!")
    print("="*70)
    print("\nTo run specific examples, import this file and call individual functions:")
    print("  from test_examples import example_1_basic_usage")
    print("  example_1_basic_usage()")


if __name__ == "__main__":
    main()

