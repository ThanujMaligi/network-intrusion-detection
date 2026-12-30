import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_dir)

from src.preprocessing.data_loader import load_and_cache_dataset

def main():
    print("================================================================================")
    print("PHASE 0 & PHASE 1: DATASET CACHING & SPLIT GENERATION (UNSW & IDS2018, 5 SEEDS)")
    print("================================================================================")

    seeds = [42, 43, 44, 45, 46]
    
    # 1. UNSW Dataset
    load_and_cache_dataset("unsw", seeds=seeds)
    
    # 2. IDS2018 Dataset (Chunked load into float32 .npy arrays)
    load_and_cache_dataset("ids2018", seeds=seeds)

    print("\nPHASE 0 & 1 DATA CACHING COMPLETE FOR ALL 5 SEEDS.")

if __name__ == '__main__':
    main()
