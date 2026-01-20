import numpy as np
import torch

print("Loading logits...")
b = np.load('baseline_new_logits.npy', allow_pickle=True).item()
i = np.load('improved_logits.npy', allow_pickle=True).item()

print("Applying Softmax...")
probs_b = torch.softmax(torch.tensor(b['logits']), dim=1).numpy()
probs_i = torch.softmax(torch.tensor(i['logits']), dim=1).numpy()

print("Ensembling (Probabilities)...")
# Simple Average
ens_probs = (probs_b + probs_i) / 2.0

# Convert back to 'fake' logits for calibration script compatibility
# (Adding epsilon to avoid log(0))
ens_logits = np.log(ens_probs + 1e-6)

ens_data = {
    'logits': ens_logits,
    'targets': b['targets']
}

output_path = 'ensemble_logits.npy'
np.save(output_path, ens_data)
print(f"Saved ensemble logits (from softmax) to {output_path}")
