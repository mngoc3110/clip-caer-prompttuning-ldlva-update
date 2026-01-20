import numpy as np
import argparse
from sklearn.metrics import confusion_matrix, classification_report
import torch

def main():
    parser = argparse.ArgumentParser(description='Merge Logits from .npy files')
    parser.add_argument('--baseline', type=str, required=True, help='Path to baseline logits .npy')
    parser.add_argument('--improved', type=str, required=True, help='Path to improved logits .npy')
    parser.add_argument('--mix-weights', nargs='+', type=float, 
                        default=[0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        help='Mixing weights for Baseline model per class (0.0 to 1.0)')
    args = parser.parse_args()

    # Load data
    data_b = np.load(args.baseline, allow_pickle=True).item()
    data_i = np.load(args.improved, allow_pickle=True).item()

    logits_b = torch.tensor(data_b['logits'])
    logits_i = torch.tensor(data_i['logits'])
    targets = data_b['targets'] # Assume targets are same (must use same annotation file!)

    # Check consistency
    if not np.array_equal(targets, data_i['targets']):
        print("Error: Targets in two files do not match! Did you use the same annotation file?")
        return

    # Softmax
    probs_b = torch.softmax(logits_b, dim=1)
    probs_i = torch.softmax(logits_i, dim=1)

    # Mixing
    num_classes = probs_b.shape[1]
    weights = torch.tensor(args.mix_weights, dtype=torch.float32)

    if len(weights) < num_classes:
        weights = torch.cat([weights, torch.zeros(num_classes - len(weights))])
    else:
        weights = weights[:num_classes]

    print(f"Mixing Weights (Baseline importance): {weights.tolist()}")
    weights = weights.view(1, -1)
    
    # Formula
    probs_final = weights * probs_b + (1.0 - weights) * probs_i
    preds = probs_final.argmax(dim=1).numpy()

    # Metrics
    class_names = ['Neutrality', 'Enjoyment', 'Confusion', 'Fatigue', 'Distraction.'] # Hardcoded for now
    
    cm = confusion_matrix(targets, preds)
    war = (preds == targets).mean() * 100
    with np.errstate(divide='ignore', invalid='ignore'):
        class_acc = cm.diagonal() / cm.sum(axis=1)
    uar = np.nanmean(class_acc) * 100

    print("\n" + "="*60)
    print(f"[OFFLINE ENSEMBLE RESULTS]")
    print(f"WAR: {war:.3f}%")
    print(f"UAR: {uar:.3f}%")
    print("="*60)
    
    print("\nPer-class Recall:")
    for i, name in enumerate(class_names):
        print(f"  {name}: {class_acc[i]*100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(targets, preds, target_names=class_names))

if __name__ == '__main__':
    main()
