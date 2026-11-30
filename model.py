import numpy as np
import matplotlib.pyplot as plt

from data_model import processed_data
from data_model import fmin, bins_per_octave, lowest_pitch

# creates features and labels from each recording.
def load_dataset(split):
    files = sorted(processed_data.glob(f"{split}_*.npz"))
    
    if not files:
        raise FileNotFoundError(f"No files found for {split}")
    
    features = []
    labels = []
    
    for file in files:
        with np.load(file) as recording:
            features.append(recording["logC"])
            labels.append(recording["R"])
    
    features = np.concatenate(features, axis = 1)
    labels = np.concatenate(labels, axis = 1)
    
    return features, labels

# calculates mean and std dev for each frequency bin
def calculate_statistics(features):
    mean = np.mean(features, axis = 1, keepdims = True)
    std = np.std(features, axis = 1, keepdims = True)
    
    std = np.maximum(std, 1e-8)
    
    return mean, std

# standardizes each frequency bin
def standardize_features(features, mean, std):
    return (features - mean) / std

# sigmoid function
def sigmoid(z):
    # in case too big
    z = np.clip(z, -80, 80)
    return 1 / (1 + np.exp(-z))

# calculates predicted probability for each piano key at each frame
def predict_probabilities(features, weights, bias):
    z = weights @ features + bias
    return sigmoid(z)

# calculates log reg cost with L2 regularizaiton
def calculate_cost(features, labels, weights, bias, regularization = 0):
    number_frames = features.shape[1]
    z = weights @ features + bias
    logistic_cost = np.sum(np.logaddexp(0, z) - labels * z) / number_frames
    regularization_cost = (regularization / 2) * np.sum(weights ** 2)
    
    return logistic_cost + regularization_cost

# trains log reg classifiers using grad descent
def train_model(features, labels, alpha = 0.01, number_iterations = 500, regularization = 0):
    number_features, number_frames = features.shape
    number_outputs = labels.shape[0]
    
    weights = np.zeros((number_outputs, number_features))
    bias = np.zeros((number_outputs, 1))
    
    cost_history = []
    
    for iteration in range(number_iterations):
        probabilities = predict_probabilities(features, weights, bias)
        
        error = probabilities - labels
        
        weight_gradient = (error @ features.T) / number_frames
        weight_gradient += regularization * weights
        
        bias_gradient = np.mean(error, axis = 1, keepdims = True)
        
        weights = weights - alpha * weight_gradient
        bias = bias - alpha * bias_gradient
        
        cost = calculate_cost(features, labels, weights, bias, regularization)
        cost_history.append(cost)
        
        if (iteration + 1) % 50 == 0:
            print(f"Iteration {iteration + 1}: Cost = {cost:.6f}")
            
    return weights, bias, cost_history

# converts predicted probabilities into binary piano roll
def predict_labels(probabilities, threshold = 0.5):
    return (probabilities >= threshold).astype(np.uint8)

# evaluates model using precision, recall, and f1
def evaluate_model(predictions, labels):
    tp = np.sum((predictions == 1) & (labels == 1))
    fp = np.sum((predictions == 1) & (labels == 0))
    fn = np.sum((predictions == 0) & (labels == 1))
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    return precision, recall, f1

# finds best threshold
def select_threshold(probabilities, labels):
    thresholds = np.arange(0.05, 1, 0.05)
    
    best_threshold = 0
    best_f1 = -1
    precision_history = []
    recall_history = []
    f1_history = []
    
    for threshold in thresholds:
        predictions = predict_labels(probabilities, threshold)
        precision, recall, f1 = evaluate_model(predictions, labels)
        
        precision_history.append(precision)
        recall_history.append(recall)
        f1_history.append(f1)
        
        print(f"Threshold: {threshold:.2f}, Precision: {precision:.4f}, Recall: {recall:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold, thresholds, precision_history, recall_history, f1_history
           
# trying to find what the best regularization is 
def regularization_experiment(train_features, train_labels, validation_features, validation_labels):
    regularization_values = [0, 0.00001, 0.0001, 0.001, 0.01, 0.1]
    
    results = []
    
    for regularization in regularization_values:
        print(f"\nRegularization: {regularization}")
        
        weights, bias, cost_history = train_model(train_features, train_labels, alpha = 0.1, number_iterations = 500, regularization = regularization)
        probabilities = predict_probabilities(validation_features, weights, bias)
        best_threshold, _, _, _, _ = select_threshold(probabilities, validation_labels)
        predictions = predict_labels(probabilities, best_threshold)
        precision, recall, f1 = evaluate_model(predictions, validation_labels)
        
        results.append({
            "regularization": regularization,
            "threshold": best_threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "weights": weights,
            "bias": bias,
            "cost_history": cost_history
            })
        
    return results

def visualize_weights(weights):
    frequencies = fmin * 2 ** (np.arange(weights.shape[1]) / bins_per_octave)
    pitches = [45, 57, 69]
    note_names = ["A2", "A3", "A4"]
    fig, axes = plt.subplots(3, 1, figsize = (10, 9))
    
    for index, pitch in enumerate(pitches):
        key = pitch - lowest_pitch
        fundamental = 440 * 2 ** ((pitch - 69) / 12)
        
        axes[index].plot(frequencies, weights[key], label = "Learned weights")
        
        for harmonic in range(1, 6):
            frequency = fundamental * harmonic
            
            if frequency <= frequencies[-1]:
                axes[index].axvline(frequency, color = "red", linestyle = "--", alpha = 0.5, label = "Fundamental and harmonics" if harmonic == 1 else None)
        
        axes[index].axhline(0, color = "gray", alpha = 0.5)
        axes[index].set_xscale("log")
        axes[index].set_title(note_names[index])
        axes[index].set_xlabel("Frequency (Hz)")
        axes[index].set_ylabel("Weight")
        axes[index].grid()
        axes[index].legend()
        
    plt.tight_layout()
    plt.savefig("learned_weights.png")
    plt.show()
        
if __name__ == "__main__":
    train_features, train_labels = load_dataset("train")
    validation_features, validation_labels = load_dataset("val")

    mean, std = calculate_statistics(train_features)

    train_features = standardize_features(train_features, mean, std)
    validation_features = standardize_features(validation_features, mean, std)

    results = regularization_experiment(train_features, train_labels, validation_features, validation_labels)

    # print results for each regularization strength.
    for result in results:
        print(f"Lambda: {result['regularization']}, "f"Threshold: {result['threshold']:.2f}, "f"Precision: {result['precision']:.4f}, "f"Recall: {result['recall']:.4f}, "f"F1: {result['f1']:.4f}")

    # selects the model with the highest validation f1.
    best_model = max(results, key = lambda result: result["f1"])

    # saves the best model and training statistics.
    np.savez_compressed("best_model.npz", weights = best_model["weights"], bias = best_model["bias"], regularization = best_model["regularization"], threshold = best_model["threshold"], mean = mean, std = std)

    print(f"\nBest lambda: {best_model['regularization']}")
    print(f"Best threshold: {best_model['threshold']:.2f}")
    print(f"Best validation F1: {best_model['f1']:.4f}")

    regularization_values = [str(result["regularization"]) for result in results]
    f1_scores = [result["f1"] for result in results]

    plt.figure(figsize = (8, 5))
    plt.plot(regularization_values, f1_scores, marker = "o")
    plt.xlabel("Regularization Strength")
    plt.ylabel("Validation F1 Score")
    plt.title("Effect of L2 Regularization")
    plt.grid()
    plt.tight_layout()
    plt.savefig("regularization_experiment.png")
    plt.show()

    visualize_weights(best_model["weights"])