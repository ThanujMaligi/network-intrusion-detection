import numpy as np
import pandas as pd

class BehaviorSentenceGenerator:
    """
    Stage 3.2 & 3.3: Unbiased Behavior Description & Query Phrase Generator.
    Abstracts feature-level attributions into human-readable domain sentences
    and builds unbiased semantic query phrases from empirical feature group attributions.
    Separates testbed-sensitive features (TTL, TCP window) into environmental metadata.
    """
    def __init__(self, feature_names):
        self.feature_names = feature_names

        self.groups_def = {
            'volume': ['IN_BYTES', 'IN_PKTS', 'OUT_BYTES', 'OUT_PKTS', 'NUM_PKTS_UP_TO_128_BYTES', 
                       'NUM_PKTS_128_TO_256_BYTES', 'NUM_PKTS_256_TO_512_BYTES', 'NUM_PKTS_512_TO_1024_BYTES', 'NUM_PKTS_1024_TO_1514_BYTES'],
            'rate/throughput': ['SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES', 'SRC_TO_DST_AVG_THROUGHPUT', 'DST_TO_SRC_AVG_THROUGHPUT'],
            'duration': ['FLOW_DURATION_MILLISECONDS', 'DURATION_IN', 'DURATION_OUT'],
            'TCP flags': ['TCP_FLAGS', 'CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS'],
            'packet sizes': ['LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT', 'MIN_IP_PKT_LEN', 'MAX_IP_PKT_LEN'],
            'ports/L7': ['L4_SRC_PORT', 'L4_DST_PORT', 'L7_PROTO'],
            'protocol': ['PROTOCOL'],
            'retransmission': ['RETRANSMITTED_IN_BYTES', 'RETRANSMITTED_IN_PKTS', 'RETRANSMITTED_OUT_BYTES', 'RETRANSMITTED_OUT_PKTS'],
            'ICMP/DNS/FTP': ['ICMP_TYPE', 'ICMP_IPV4_TYPE', 'DNS_QUERY_ID', 'DNS_QUERY_TYPE', 'FTP_COMMAND_RET_CODE']
        }

        # Testbed-sensitive features kept as separate environmental metadata
        self.testbed_feats = set(['MIN_TTL', 'MAX_TTL', 'DNS_TTL_ANSWER', 'TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT'])

        self.feat_to_group = {}
        for g_name, g_feats in self.groups_def.items():
            for f in g_feats:
                if f in self.feature_names:
                    self.feat_to_group[f] = g_name

    def generate_behavior_summary(self, x_norm, attribution_result, top_n_groups=3):
        """
        Generates behavior sentence, unbiased semantic query phrase, and environmental metadata.
        """
        full_df = attribution_result['full_attributions']
        
        # Calculate group shares and signed group deviations (z-scores)
        group_shares = {g: 0.0 for g in self.groups_def.keys()}
        group_z_sums = {g: [] for g in self.groups_def.keys()}
        
        tb_sens_share = 0.0

        for _, row in full_df.iterrows():
            f_name = row['feature']
            pct = row['contribution_pct']
            f_idx = self.feature_names.index(f_name)
            z_val = x_norm[f_idx]

            if f_name in self.testbed_feats:
                tb_sens_share += pct
            else:
                g_name = self.feat_to_group.get(f_name, None)
                if g_name in group_shares:
                    group_shares[g_name] += pct
                    group_z_sums[g_name].append(z_val)

        # Compute average z-score per non-testbed group
        group_z_avg = {}
        for g, z_list in group_z_sums.items():
            group_z_avg[g] = float(np.mean(z_list)) if len(z_list) > 0 else 0.0

        # Sort non-testbed groups by share
        sorted_groups = sorted(group_shares.items(), key=lambda x: x[1], reverse=True)
        top_groups = sorted_groups[:top_n_groups]

        descriptors = []
        unbiased_terms = []

        for g_name, share in top_groups:
            if share < 1.0:
                continue
            z_val = group_z_avg[g_name]
            
            # Magnitude description
            if abs(z_val) > 4.0:
                mag_str = "far"
            elif abs(z_val) > 2.0:
                mag_str = "significantly"
            else:
                mag_str = "moderately"

            # Direction description
            dir_str = "above" if z_val >= 0 else "below"

            descriptors.append(f"{g_name} features {mag_str} {dir_str} benign median (z={z_val:+.1f})")
            unbiased_terms.append(f"{g_name} network activity {dir_str} normal")

        behavior_sentence = "; ".join(descriptors) if descriptors else "Standard network behavior deviation"
        query_phrase = "; ".join(unbiased_terms) if unbiased_terms else "Anomalous network flow pattern"

        env_metadata = f"environmental indicator: TTL/window differs from benign profile (share {tb_sens_share:.1f}%)"

        # Dataset-specific likely benign anomaly hint:
        # Low testbed-sensitive share (<25%) and non-testbed attribution dominated by volume, retransmission, or ICMP/DNS/FTP
        is_likely_benign = False
        top_g1 = sorted_groups[0][0] if len(sorted_groups) > 0 else ""
        if tb_sens_share < 25.0 and top_g1 in ['volume', 'retransmission', 'ICMP/DNS/FTP']:
            is_likely_benign = True

        benign_hint = " (likely benign anomaly hint)" if is_likely_benign else ""
        full_sentence = f"{behavior_sentence}. [{env_metadata}]{benign_hint}"

        return {
            'behavior_sentence': behavior_sentence,
            'semantic_query_phrase': query_phrase,
            'env_metadata': env_metadata,
            'full_summary': full_sentence,
            'is_likely_benign_hint': is_likely_benign,
            'testbed_share': tb_sens_share,
            'top_non_testbed_group': top_g1
        }
