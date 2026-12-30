import os

data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

print("Listing all files inside data_dir recursively:")
for root, dirs, files in os.walk(data_dir):
    for f in files:
        if "ids2018" in f.lower() or "cic" in f.lower():
            print(f"FOUND MATCH: {os.path.join(root, f)}")
