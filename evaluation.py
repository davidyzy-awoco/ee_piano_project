import numpy as np
import matplotlib.pyplot as plt

from model import load_dataset, standardize_features, predict_probabilities, predict_labels, evaluate_model
from data_model import lowest_pitch

with np.load("best_model.npz") as model:
    weights = model["weights"]
    bias = model["bias"]
    threshold = model["threshold"].item()
    regularization = model["regularization"].item()
    mean = model["mean"]
    std = model["std"]
    
test_features, test_labels = load_dataset("test")
test_features = standardize_features(test_features, mean, std)
test_probabilities = predict_probabilities(test_features, weights, bias)
test_predictions = predict_labels(test_probabilities, threshold)

precision, recall, f1 = evaluate_model(test_predictions, test_labels)

print(f"Regularization: {regularization}")
print(f"Threshold: {threshold:.2f}")
print(f"Test precision: {precision:.4f}")
print(f"Test recall: {recall:.4f}")
print(f"Test F1: {f1:.4f}")