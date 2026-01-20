import os

def read_paths(filepath):
    paths = set()
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split(' ')
            if parts:
                paths.add(parts[0]) # Video path is the first column
    return paths

def check_leakage():
    base = "RAER/annotation"
    train_file = os.path.join(base, "train_80.txt")
    val_file = os.path.join(base, "val_20.txt")
    test_file = os.path.join(base, "test.txt")

    print(f"Reading {train_file}...")
    train_paths = read_paths(train_file)
    
    print(f"Reading {val_file}...")
    val_paths = read_paths(val_file)
    
    print(f"Reading {test_file}...")
    test_paths = read_paths(test_file)

    # Check intersections
    leak_train_val = train_paths.intersection(val_paths)
    leak_train_test = train_paths.intersection(test_paths)
    leak_val_test = val_paths.intersection(test_paths)

    print("\n--- LEAKAGE REPORT ---")
    if leak_train_val:
        print(f"[FAIL] Train & Val overlap: {len(leak_train_val)} samples!")
        print(list(leak_train_val)[:5])
    else:
        print("[PASS] Train & Val are disjoint.")

    if leak_train_test:
        print(f"[FAIL] Train & Test overlap: {len(leak_train_test)} samples!")
        print(list(leak_train_test)[:5])
    else:
        print("[PASS] Train & Test are disjoint.")

    if leak_val_test:
        print(f"[FAIL] Val & Test overlap: {len(leak_val_test)} samples!")
        print(list(leak_val_test)[:5])
    else:
        print("[PASS] Val & Test are disjoint.")

if __name__ == "__main__":
    check_leakage()
