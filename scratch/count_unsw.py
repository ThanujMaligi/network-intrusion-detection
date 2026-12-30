import os
import pandas as pd

project_dir = r"C:\Users\malig\.gemini\antigravity\scratch\network-intrusion-detection"
csv_path = os.path.join(project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")

print("--- ITEM 2 RAW ATTACK COUNTS IN NF-UNSW-NB15-v2.csv ---", flush=True)
df = pd.read_csv(csv_path, usecols=['Attack'])
print("Total Rows:", len(df), flush=True)
counts = df['Attack'].value_counts()
print(counts.to_string(), flush=True)
print("Total Benign Rows:", counts.get('Benign', 0), flush=True)
print("Total Non-Benign Attack Rows:", len(df) - counts.get('Benign', 0), flush=True)
