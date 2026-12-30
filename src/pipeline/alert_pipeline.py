import os
import numpy as np
import pandas as pd
import torch

from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator
from src.threshold.mad_threshold import MADThreshold
from src.threshold.safety_gate import SafetyGate
from src.explanation.xai_attribution import FeatureAttributionCalculator
from src.explanation.behavior_generator import BehaviorSentenceGenerator
from src.explanation.evidence_verifier import EvidenceVerifier
from src.explanation.mitre_rag import NumpyCosineStore
from src.advisory.advisory_generator import SecurityAdvisoryGenerator

DEFAULT_FEATURE_NAMES = [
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

class NIDSAlertPipeline:
    """
    Stage 3.5: End-to-End NIDS Alert & Explanation Pipeline.
    Orchestrates scaling, DAE reconstruction, SRE scoring, MAD/Safety Gate thresholding,
    XAI feature attribution, behavior sentence generation, precision-gated rule verification (>=50%),
    MITRE ATT&CK metadata lookup, and LLM Security Advisory generation.
    """
    def __init__(self, project_dir=None, llm_provider="none", base_tau=2.0522, feature_names=None):
        if project_dir is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_dir = os.path.abspath(os.path.join(script_dir, "..", ".."))

        self.project_dir = project_dir
        self.base_tau = base_tau
        self.current_tau = base_tau
        self.feature_names = feature_names or DEFAULT_FEATURE_NAMES

        self.scaler = NetFlowScaler()
        self.dae = DenoisingAutoencoder(in_dim=len(self.feature_names), hidden_dims=[32, 16], latent_dim=8, noise_factor=0.1)
        self.sre_calc = SRECalculator(eps=1e-8, percentile_cap=99.9)

        self.safety_gate = SafetyGate(max_anomaly_ratio=0.09, hard_max_threshold=2.0 * base_tau)
        self.xai = FeatureAttributionCalculator(self.sre_calc, self.feature_names)
        self.gen = BehaviorSentenceGenerator(self.feature_names)
        self.verifier = EvidenceVerifier(tau_sim=0.50, delta=0.02, strict_benign=True, min_precision=0.50)
        
        mitre_json = os.path.join(self.project_dir, "data", "mitre_attack_parsed.json")
        self.vector_store = NumpyCosineStore(mitre_json) if os.path.exists(mitre_json) else None
        self.advisory_gen = SecurityAdvisoryGenerator(provider=llm_provider)

        self.is_fitted = False

    def fit_from_unsw(self, unsw_path=None, seed=42):
        """
        Fits scaler, trains DAE, and calibrates SRE variances using UNSW benign data.
        """
        if unsw_path is None:
            unsw_path = os.path.join(self.project_dir, "data", "nf_unsw_nb15_v2", "NF-UNSW-NB15-v2.csv")

        df = pd.read_csv(unsw_path)
        drop_cols = [c for c in ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR'] if c in df.columns]
        df = df.drop(columns=drop_cols)

        feature_cols = [c for c in df.columns if c not in ['Label', 'Attack']]
        self.feature_names = feature_cols
        self.xai.feature_names = feature_cols
        self.gen.feature_names = feature_cols

        y_attack = df['Attack'].values
        X_raw = df[feature_cols].values.astype(np.float32)

        idx_benign = np.where(y_attack == 'Benign')[0]
        np.random.seed(seed)
        torch.manual_seed(seed)
        np.random.shuffle(idx_benign)

        train_b = idx_benign[:100000]
        val_b = idx_benign[100000:110000]

        # Fit Scaler
        self.scaler.fit(X_raw[train_b])
        X_norm_tr = self.scaler.transform(X_raw[train_b])
        X_norm_val = self.scaler.transform(X_raw[val_b])

        # Train DAE
        opt = torch.optim.Adam(self.dae.parameters(), lr=1e-3)
        crit = torch.nn.MSELoss()
        loader = torch.utils.data.DataLoader(torch.tensor(X_norm_tr, dtype=torch.float32), batch_size=256, shuffle=True)

        self.dae.train()
        for _ in range(10):
            for b in loader:
                opt.zero_grad()
                l = crit(self.dae(b), b)
                l.backward()
                opt.step()

        self.dae.eval()
        with torch.no_grad():
            rec_val = self.dae(torch.tensor(X_norm_val, dtype=torch.float32)).numpy()

        # Fit SRE
        self.sre_calc.fit_benign_variances(X_norm_val, rec_val)
        self.is_fitted = True
        return self

    def process_flow(self, flow_vector, flow_id="FLOW-001", true_class="Unknown"):
        """
        Processes a single raw feature flow vector through the complete pipeline.
        Returns a structured alert object.
        """
        if not self.is_fitted:
            raise RuntimeError("NIDSAlertPipeline is not fitted. Call fit_from_unsw first.")

        x_raw = np.array(flow_vector, dtype=np.float32).reshape(1, -1)
        x_norm = self.scaler.transform(x_raw)[0]

        with torch.no_grad():
            x_recon = self.dae(torch.tensor(x_norm.reshape(1, -1), dtype=torch.float32)).numpy()[0]

        sre_score = float(self.sre_calc.compute_sre(x_norm.reshape(1, -1), x_recon.reshape(1, -1))[0])
        tau = self.current_tau

        is_anomaly = sre_score >= tau

        # XAI Attribution & Behavior Description
        xai_res = self.xai.compute_attribution_single(x_norm, x_recon, top_k=41)
        b_info = self.gen.generate_behavior_summary(x_norm, xai_res)

        # Precision-Gated Rule Candidate Evaluation
        cand_eval = self.verifier.evaluate_rule_candidate(b_info)

        # MITRE Metadata Lookup
        mitre_meta = None
        if cand_eval['candidate_id'] and self.vector_store:
            mitre_meta = self.vector_store.get_technique_by_id(cand_eval['candidate_id'])

        # Top Attributions
        top_attrs = []
        for feat in xai_res.get('top_features', [])[:4]:
            top_attrs.append({
                'feature': feat['feature'],
                'group': feat.get('group', 'Volume'),
                'z_score': feat.get('z_score', 0.0),
                'description': f"Attribution share {feat.get('contribution_pct', 0.0):.1f}%"
            })

        # Environmental Indicators
        env_inds = []
        for k, v in b_info.get('environmental_indicators', {}).items():
            env_inds.append({'name': k, 'share': v})

        # Context for Advisory Generator
        alert_context = {
            'flow_id': flow_id,
            'true_class': true_class,
            'sre_score': sre_score,
            'tau_base': tau,
            'sre_ratio': sre_score / tau if tau > 0 else 0.0,
            'is_anomaly': is_anomaly,
            'behavior_sentence': b_info['behavior_sentence'],
            'semantic_query_phrase': b_info['semantic_query_phrase'],
            'is_likely_benign_hint': b_info['is_likely_benign_hint'],
            'candidate_info': cand_eval,
            'mitre_metadata': mitre_meta,
            'top_attributions': top_attrs,
            'environmental_indicators': env_inds
        }

        # Generate Security Advisory
        advisory_md = self.advisory_gen.generate_advisory(alert_context)
        alert_context['security_advisory_md'] = advisory_md

        return alert_context
