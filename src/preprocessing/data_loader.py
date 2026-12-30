import os
import sys
import numpy as np
import pandas as pd

DEFAULT_FEATURE_COLS = [
    'L4_SRC_PORT', 'L4_DST_PORT', 'PROTOCOL', 'L7_PROTO', 'IN_BYTES', 'IN_PKTS',
    'OUT_BYTES', 'OUT_PKTS', 'TCP_FLAGS', 'CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS',
    'FLOW_DURATION_MILLISECONDS', 'DURATION_IN', 'DURATION_OUT', 'MIN_TTL', 'MAX_TTL',
    'LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT', 'MIN_IP_PKT_LEN', 'MAX_IP_PKT_LEN',
    'SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES', 'RETRANSMITTED_IN_BYTES',
    'RETRANSMITTED_IN_PKTS', 'RETRANSMITTED_OUT_BYTES', 'RETRANSMITTED_OUT_PKTS',
    'SRC_TO_DST_AVG_THROUGHPUT', 'DST_TO_SRC_AVG_THROUGHPUT', 'NUM_PKTS_UP_TO_128_BYTES',
    'NUM_PKTS_128_TO_256_BYTES', 'NUM_PKTS_256_TO_512_BYTES', 'NUM_PKTS_512_TO_1024_BYTES',
    'NUM_PKTS_1024_TO_1514_BYTES', 'TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT', 'ICMP_TYPE',
    'ICMP_IPV4_TYPE', 'DNS_QUERY_ID', 'DNS_QUERY_TYPE', 'DNS_TTL_ANSWER', 'FTP_COMMAND_RET_CODE'
]

DROP_COLS = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR']

def load_and_cache_dataset(dataset_name="unsw", data_dir=None, cache_dir=None, seeds=[42, 43, 44, 45, 46]):
    """
    Phase 0 & Phase 1: Load raw dataset CSV, drop IP address features (41 features remain),
    build disjoint splits (train, val_a, val_b, test_benign, test_attacks), and cache as float32 .npy arrays.
    
    For IDS2018, chunked reading (chunksize=250,000) is used to load and process the 3.07 GB CSV efficiently.
    """
    if data_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.abspath(os.path.join(script_dir, "..", "..", "data"))

    if cache_dir is None:
        cache_dir = os.path.join(data_dir, f"cache_{dataset_name}")
    os.makedirs(cache_dir, exist_ok=True)

    if dataset_name.lower() == "unsw":
        csv_path = os.path.join(data_dir, "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")
    elif dataset_name.lower() in ["ids2018", "ids"]:
        csv_path = os.path.join(data_dir, "nf_cse_cic_ids2018_v2", "NF-CSE-CIC-IDS2018-v2.csv")
        if not os.path.exists(csv_path):
            csv_path = os.path.join(data_dir, "NF-CSE-CIC-IDS2018-v2.csv")
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    print(f"\n================================================================================")
    print(f"LOADING AND CACHING {dataset_name.upper()} DATASET FROM: {csv_path}")
    print(f"================================================================================")

    if dataset_name.lower() == "unsw":
        df = pd.read_csv(csv_path)
        df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
        feature_cols = [c for c in df.columns if c not in ['Label', 'Attack']]
        X_all = np.nan_to_num(df[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        y_attack = df['Attack'].values
        row_ids = np.arange(len(df), dtype=np.uint64)

        for seed in seeds:
            seed_dir = os.path.join(cache_dir, f"seed_{seed}")
            os.makedirs(seed_dir, exist_ok=True)
            
            idx_b = np.where(y_attack == 'Benign')[0]
            np.random.seed(seed)
            np.random.shuffle(idx_b)

            val_a_idx = idx_b[:50000]
            val_b_idx = idx_b[50000:100000]
            test_b_idx = idx_b[100000:300000] if len(idx_b) >= 300000 else idx_b[100000:100000 + int(len(idx_b)*0.3)]
            train_b_idx = idx_b[len(val_a_idx) + len(val_b_idx) + len(test_b_idx):]

            # Automated Split Disjointness Assertions (G2)
            s_tr = set(train_b_idx); s_va = set(val_a_idx); s_vb = set(val_b_idx); s_te = set(test_b_idx)
            assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_vb) and s_tr.isdisjoint(s_te)
            assert s_va.isdisjoint(s_vb) and s_va.isdisjoint(s_te) and s_vb.isdisjoint(s_te)

            np.save(os.path.join(seed_dir, "X_train_b.npy"), X_all[train_b_idx])
            np.save(os.path.join(seed_dir, "X_val_a_b.npy"), X_all[val_a_idx])
            np.save(os.path.join(seed_dir, "X_val_b_b.npy"), X_all[val_b_idx])
            np.save(os.path.join(seed_dir, "X_test_b.npy"), X_all[test_b_idx])
            np.save(os.path.join(seed_dir, "row_ids_test_b.npy"), row_ids[test_b_idx])

            # Attacks (All attack flows, no caps, never in train/val)
            attack_classes = [c for c in np.unique(y_attack) if c != 'Benign']
            attack_data = {}
            for att in attack_classes:
                att_idx = np.where(y_attack == att)[0]
                # Assert held-out class absent from train/val
                assert set(att_idx).isdisjoint(s_tr) and set(att_idx).isdisjoint(s_va) and set(att_idx).isdisjoint(s_vb)
                attack_data[att] = {
                    'X': X_all[att_idx],
                    'row_ids': row_ids[att_idx],
                    'count': len(att_idx)
                }
            np.save(os.path.join(seed_dir, "attacks_dict.npy"), attack_data)
            
            # Natural stream composition
            np.save(os.path.join(seed_dir, "X_all_features.npy"), X_all)
            np.save(os.path.join(seed_dir, "y_attack_all.npy"), y_attack)

            print(f"  [Seed {seed}] UNSW Cached: Train={len(train_b_idx)}, ValA={len(val_a_idx)}, ValB={len(val_b_idx)}, TestB={len(test_b_idx)}, Attack Classes={len(attack_classes)}")

    elif dataset_name.lower() in ["ids2018", "ids"]:
        # Chunked reader for IDS2018 (3.07 GB)
        print("  Processing IDS2018 in 250,000-row chunks...")
        chunk_idx = 0
        total_rows = 0
        
        # Read column header first
        header_df = pd.read_csv(csv_path, nrows=1)
        feature_cols = [c for c in header_df.columns if c not in DROP_COLS and c not in ['Label', 'Attack']]

        benign_chunks = []
        attack_chunks = []

        for chunk in pd.read_csv(csv_path, chunksize=250000, low_memory=False):
            chunk = chunk.drop(columns=[c for c in DROP_COLS if c in chunk.columns])
            chunk_idx += len(chunk)
            total_rows += len(chunk)

            chunk['Attack'] = chunk['Attack'].astype(str)
            b_sub = chunk[chunk['Attack'] == 'Benign']
            a_sub = chunk[chunk['Attack'] != 'Benign']

            if len(b_sub) > 0:
                benign_chunks.append(b_sub[feature_cols].values.astype(np.float32))
            if len(a_sub) > 0:
                attack_chunks.append(a_sub[['Attack'] + feature_cols])

            print(f"    Chunk processed: total rows read = {total_rows:,}", end='\r')
        print(f"\n  IDS2018 total rows read: {total_rows:,}")

        X_benign_all = np.nan_to_num(np.vstack(benign_chunks), nan=0.0, posinf=0.0, neginf=0.0)
        df_attack_all = pd.concat(attack_chunks, axis=0).reset_index(drop=True)
        y_attack_att = df_attack_all['Attack'].values
        X_attack_all = np.nan_to_num(df_attack_all[feature_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        print(f"  Total Benign Rows: {len(X_benign_all):,}, Total Attack Rows: {len(X_attack_all):,}")

        for seed in seeds:
            seed_dir = os.path.join(cache_dir, f"seed_{seed}")
            os.makedirs(seed_dir, exist_ok=True)

            idx_b = np.arange(len(X_benign_all))
            np.random.seed(seed)
            np.random.shuffle(idx_b)

            val_a_idx = idx_b[:50000]
            val_b_idx = idx_b[50000:100000]
            test_b_idx = idx_b[100000:600000] # 500k benign test flows
            train_b_idx = idx_b[600000:3600000] if len(idx_b) >= 3600000 else idx_b[600000:] # At least 3 Million benign rows for training

            np.save(os.path.join(seed_dir, "X_train_b.npy"), X_benign_all[train_b_idx])
            np.save(os.path.join(seed_dir, "X_val_a_b.npy"), X_benign_all[val_a_idx])
            np.save(os.path.join(seed_dir, "X_val_b_b.npy"), X_benign_all[val_b_idx])
            np.save(os.path.join(seed_dir, "X_test_b.npy"), X_benign_all[test_b_idx])

            attack_classes = [c for c in np.unique(y_attack_att) if c != 'Benign']
            attack_data = {}
            for att in attack_classes:
                att_idx = np.where(y_attack_att == att)[0]
                attack_data[att] = {
                    'X': X_attack_all[att_idx],
                    'count': len(att_idx)
                }
            np.save(os.path.join(seed_dir, "attacks_dict.npy"), attack_data)
            print(f"  [Seed {seed}] IDS2018 Cached: Train={len(train_b_idx):,}, ValA={len(val_a_idx):,}, ValB={len(val_b_idx):,}, TestB={len(test_b_idx):,}, Attack Classes={len(attack_classes)}")

    print(f"Successfully cached {dataset_name.upper()} splits to {cache_dir}")

if __name__ == '__main__':
    load_and_cache_dataset("unsw")
    load_and_cache_dataset("ids2018")
