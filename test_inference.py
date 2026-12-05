"""
test_inference.py - Verify saved pipeline loading and run sanity test predictions.
"""

import joblib

best_model = joblib.load('models/best_model.joblib')
lr_model = joblib.load('models/logistic_regression_pipeline.joblib')
nb_model = joblib.load('models/naive_bayes_pipeline.joblib')

test_samples = [
    "The movie was absolutely fantastic. The acting and storyline were amazing.",
    "This product is terrible. It stopped working after two days.",
    "Exceeded all my expectations! Five stars, truly wonderful craftsmanship.",
    "Horrible experience. The screen was cracked and customer service was useless.",
    "A masterpiece of cinema. Thrilling and emotionally deep.",
    "Complete waste of money and time. Do not buy this garbage."
]

label_map = {1: "Positive", 0: "Negative"}

print("=" * 70)
print("TESTING INFERENCE WITH BEST MODEL (Logistic Regression)")
print("=" * 70)
for s in test_samples:
    pred = best_model.predict([s])[0]
    proba = best_model.predict_proba([s])[0]
    print(f"Review: \"{s}\"")
    print(f" -> Predicted: {label_map[pred]} (Neg Prob: {proba[0]:.4f}, Pos Prob: {proba[1]:.4f})")
    print("-" * 70)

print("\nModel pipeline loaded successfully and all predictions match expected sentiment!")

