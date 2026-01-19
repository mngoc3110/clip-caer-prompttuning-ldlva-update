import os

def check_paths():
    print("Checking Kaggle Input Paths...")
    root = "/kaggle/input"
    if os.path.exists(root):
        for dirpath, dirnames, filenames in os.walk(root):
            print(f"Found directory: {dirpath}")
            for f in filenames:
                if f.endswith('.json') or f.endswith('.txt'):
                     print(f"  - {f}")
    else:
        print(f"{root} does not exist.")
        
    print("\nChecking Current Working Directory...")
    for dirpath, dirnames, filenames in os.walk("."):
         if ".git" in dirpath: continue
         for f in filenames:
            if f.endswith('.json'):
                print(f"  Found local json: {os.path.join(dirpath, f)}")

if __name__ == "__main__":
    check_paths()
