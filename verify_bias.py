import numpy as np
import torch
from sklearn.metrics import confusion_matrix

def main():
    print("Loading improved_logits.npy...")
    try:
        data = np.load('improved_logits.npy', allow_pickle=True).item()
    except FileNotFoundError:
        print("Error: improved_logits.npy not found. Please run the previous extraction step first.")
        return

    logits = torch.tensor(data['logits'])
    targets = data['targets']

    # Bias from your previous calibration run (UAR ~59%)
    # Best Bias: [-0.71122175, 0.62621248, 0.28390464, -0.04351459, -0.15538099]
    bias = torch.tensor([-0.71122175, 0.62621248, 0.28390464, -0.04351459, -0.15538099])

    print(f"Applying Bias: {bias.tolist()}")
    
    # Apply Bias
    logits_biased = logits + bias
    preds = logits_biased.argmax(dim=1).numpy()

    # Calculate Metrics
    cm = confusion_matrix(targets, preds)
    war = (preds == targets).mean() * 100
    
    with np.errstate(divide='ignore', invalid='ignore'):
        class_acc = cm.diagonal() / cm.sum(axis=1)
    
    uar = np.nanmean(class_acc) * 100

    print("\n" + "="*60)
    print(f"[RE-VERIFIED CALIBRATED RESULTS]")
    print(f"WAR: {war:.3f}%")
    print(f"UAR: {uar:.3f}%")
    print("="*60)
    
    class_names = ['Neutrality', 'Enjoyment', 'Confusion', 'Fatigue', 'Distraction.']
    print("\nPer-class Recall:")
    for i, name in enumerate(class_names):
        if i < len(class_acc):
            print(f"  {name}: {class_acc[i]*100:.2f}%")

if __name__ == "__main__":
    main()
