import os
import sys
import json
import time
import datetime
import numpy as np
import pandas as pd
import torch
import streamlit as st

# Ensure project root is in sys.path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)


def _sync_windows_user_env(var_name):
    """On Windows, refresh an environment variable from HKCU\\Environment if missing in an already-open terminal."""
    if os.getenv(var_name) or sys.platform != "win32":
        return
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
            val, _ = winreg.QueryValueEx(key, var_name)
            if isinstance(val, str) and val.strip():
                os.environ[var_name] = val.strip()
    except OSError:
        pass


_sync_windows_user_env("GEMINI_API_KEY")

# Import src modules
from src.preprocessing.data_loader import load_and_cache_dataset, DEFAULT_FEATURE_COLS
from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator
from src.threshold.mad_threshold import MADThreshold
from src.drift.ks_drift import DriftMonitor
from src.threshold.safety_gate import SafetyGate
from src.explanation.tcp_decoder import decode_tcp_flags_bitmask, get_derived_network_behavior
from src.explanation.xai_attribution import FeatureAttributionCalculator
from src.explanation.behavior_generator import BehaviorSentenceGenerator
from src.explanation.evidence_verifier import EvidenceVerifier
from src.llm.advisory_service import LLMAdvisoryService
from src.advisory.pdf_report import generate_incident_pdf_bytes


@st.cache_data(show_spinner=False)
def load_mitre_metadata_dict():
    mitre_path = os.path.join(project_dir, "data", "mitre_attack_parsed.json")
    if not os.path.exists(mitre_path):
        return {}
    with open(mitre_path, "r", encoding="utf-8") as f:
        techs = json.load(f)
    return {t["id"]: t for t in techs if "id" in t}

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Super SOC Analyst Dashboard - Self-Supervised NIDS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Professional Dark-Mode SOC Theme
st.markdown("""
<style>
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .metric-card {
        background-color: #1E222D;
        border-radius: 8px;
        padding: 15px;
        border: 1px solid #2A2E3D;
        margin-bottom: 10px;
    }
    .badge-normal {
        background-color: #133E2B;
        color: #2ECC71;
        padding: 6px 12px;
        border-radius: 15px;
        font-weight: bold;
        font-size: 14px;
        border: 1px solid #2ECC71;
    }
    .badge-anomaly {
        background-color: #4A151B;
        color: #E74C3C;
        padding: 6px 12px;
        border-radius: 15px;
        font-weight: bold;
        font-size: 14px;
        border: 1px solid #E74C3C;
    }
    .badge-accepted {
        background-color: #1A365D;
        color: #3182CE;
        padding: 6px 12px;
        border-radius: 15px;
        font-weight: bold;
        font-size: 14px;
        border: 1px solid #3182CE;
    }
    .badge-abstain {
        background-color: #4A3B10;
        color: #F6AD55;
        padding: 6px 12px;
        border-radius: 15px;
        font-weight: bold;
        font-size: 14px;
        border: 1px solid #F6AD55;
    }
    .badge-gate-locked {
        background-color: #5C1D24;
        color: #FC8181;
        padding: 6px 12px;
        border-radius: 15px;
        font-weight: bold;
        border: 1px solid #FC8181;
    }
    .badge-gate-normal {
        background-color: #1C4532;
        color: #68D391;
        padding: 6px 12px;
        border-radius: 15px;
        font-weight: bold;
        border: 1px solid #68D391;
    }
    .disclaimer-banner {
        background-color: #2C2D30;
        border-left: 4px solid #E53E3E;
        padding: 10px 15px;
        margin-bottom: 20px;
        font-size: 13px;
        color: #CBD5E0;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load dataset splits
@st.cache_data(show_spinner=False)
def load_dataset_splits(ds_name, seed):
    cache_dir = os.path.join(project_dir, "data", f"cache_{ds_name}", f"seed_{seed}")
    if not os.path.exists(cache_dir):
        load_and_cache_dataset(ds_name, seeds=[seed])
    
    X_tr = np.load(os.path.join(cache_dir, "X_train_b.npy"))
    X_va = np.load(os.path.join(cache_dir, "X_val_a_b.npy"))
    X_vb = np.load(os.path.join(cache_dir, "X_val_b_b.npy"))
    X_test_b = np.load(os.path.join(cache_dir, "X_test_b.npy"))
    attacks_dict = np.load(os.path.join(cache_dir, "attacks_dict.npy"), allow_pickle=True).item()
    return X_tr, X_va, X_vb, X_test_b, attacks_dict

# Helper function to initialize and train DAE + SRE + MAD threshold INSTANTLY
@st.cache_resource(show_spinner=False)
def get_trained_engine(ds_name, seed):
    X_tr, X_va, X_vb, X_test_b, attacks_dict = load_dataset_splits(ds_name, seed)
    
    scaler = NetFlowScaler()
    scaler.fit(X_tr[:50000]) # Fast sample fit for instant load
    X_va_n = scaler.transform(X_va)
    X_vb_n = scaler.transform(X_vb)
    
    dae = DenoisingAutoencoder(in_dim=41, hidden_dims=[32, 16], latent_dim=8, noise_factor=0.15)
    
    models_dir = os.path.join(project_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, f"dae_{ds_name}_seed_{seed}.pt")
    
    if os.path.exists(model_path):
        dae.load_state_dict(torch.load(model_path, weights_only=True))
    else:
        X_tr_n = scaler.transform(X_tr[:25000])
        dae.fit_with_early_stopping(X_tr_n, X_va_n, max_epochs=2, batch_size=256, lr=1e-3, patience=2, verbose=False)
        torch.save(dae.state_dict(), model_path)
    
    rec_va_n = dae.reconstruct(X_va_n)
    sre_calc = SRECalculator(eps=1e-8, percentile_cap=99.9)
    sre_calc.fit_benign_variances(X_va_n, rec_va_n)
    
    rec_vb_n = dae.reconstruct(X_vb_n)
    scores_vb_sre = sre_calc.compute_sre(X_vb_n, rec_vb_n)
    
    med = float(np.median(scores_vb_sre))
    mad = float(np.median(np.abs(scores_vb_sre - med)))
    if mad == 0:
        mad = 1e-6
        
    drift_monitor = DriftMonitor(window_size=1000, alpha_drift=0.01, min_d=0.10, use_effect_size=True)
    drift_monitor.fit_baseline(scores_vb_sre)
    safety_gate = SafetyGate(max_anomaly_ratio=0.09, beta=0.2, cooldown_flows=500)
    verifier = EvidenceVerifier(min_precision=0.50, dataset=ds_name)
    advisory_service = LLMAdvisoryService(provider="none")
    
    return scaler, dae, sre_calc, med, mad, drift_monitor, safety_gate, verifier, advisory_service

# Sidebar Navigation & Controls
st.sidebar.title("SOC Control Panel")

ds_choice = st.sidebar.selectbox("Select Dataset Benchmark", ["UNSW", "IDS2018"], help="UNSW: 9 attack classes. IDS2018: 14 attack classes (within-dataset model).")
ds_name = ds_choice.lower()

seed_choice = st.sidebar.selectbox("Select Experiment Seed", [42, 43, 44, 45, 46])

# Load Engine & Dataset INSTANTLY
scaler, dae, sre_calc, med_val, mad_val, drift_monitor, safety_gate, verifier, advisory_service = get_trained_engine(ds_name, seed_choice)
X_tr, X_va, X_vb, X_test_b, attacks_dict = load_dataset_splits(ds_name, seed_choice)
mitre_dict = load_mitre_metadata_dict()

# Sensitivity Multiplier k Slider
k_val = st.sidebar.slider("MAD Sensitivity Multiplier (k)", min_value=3.0, max_value=4.5, value=4.5, step=0.1, help="Calibrates anomaly threshold tau = median + k * MAD on benign validation set.")
calibrated_tau = med_val + k_val * mad_val

st.sidebar.markdown("---")
st.sidebar.subheader("🤖 AI Advisory Engine (Gemini)")

llm_mode = st.sidebar.selectbox(
    "Advisory Engine Mode",
    ["Gemini API (Live AI)", "Offline Template (No LLM)"],
    help="Select Live Gemini API for real grounded SOC reasoning, or Offline Template for deterministic non-LLM output."
)

gemini_model = "gemini-3.5-flash-lite"
has_env_gemini_key = bool(os.getenv("GEMINI_API_KEY"))
if llm_mode == "Gemini API (Live AI)":
    gemini_model = st.sidebar.selectbox(
        "Gemini Model",
        ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-4-hydrogen", "gemini-4-argon", "gemini-4-neon", "gemini-4-carbon"],
        index=0
    )
    if has_env_gemini_key:
        st.sidebar.success(f"Live Gemini Ready (`{gemini_model}`) via `GEMINI_API_KEY` env var")
    else:
        st.sidebar.warning("`GEMINI_API_KEY` env var not set: no fake/default answers will be substituted in Live AI mode.")

st.sidebar.markdown("---")
st.sidebar.subheader("Replay Stream Controls")

# Flow Selection Options
attack_class_options = ["ALL BENIGN TEST"] + list(attacks_dict.keys())
selected_class = st.sidebar.selectbox("Filter Replay Class", attack_class_options)

if selected_class == "ALL BENIGN TEST":
    replay_pool = X_test_b
    flow_labels = ["Benign Test Flow"] * len(X_test_b)
else:
    att_obj = attacks_dict[selected_class]
    replay_pool = att_obj['X']
    flow_labels = [selected_class] * len(replay_pool)

num_flows = len(replay_pool)

# Stream State Management
if 'flow_idx' not in st.session_state:
    st.session_state.flow_idx = 0
if 'alert_logs' not in st.session_state:
    st.session_state.alert_logs = []

# Guard flow index if replay pool size changed
if st.session_state.flow_idx >= num_flows:
    st.session_state.flow_idx = 0

col_btn1, col_btn2, col_btn3 = st.sidebar.columns(3)
if col_btn1.button("Prev"):
    st.session_state.flow_idx = max(0, st.session_state.flow_idx - 1)
if col_btn2.button("Next"):
    st.session_state.flow_idx = min(num_flows - 1, st.session_state.flow_idx + 1)
if col_btn3.button("Reset"):
    st.session_state.flow_idx = 0

max_idx = max(0, num_flows - 1)
current_idx = min(st.session_state.flow_idx, max_idx)
flow_idx = st.sidebar.slider("Replay Flow Index", 0, max_idx, current_idx)
st.session_state.flow_idx = flow_idx

# Main Header & Disclaimer Banner
st.title("🛡️ Super SOC Analyst Dashboard")
st.markdown("### Self-Supervised & Evidence-Grounded Network Intrusion Detection System")

if llm_mode == "Gemini API (Live AI)":
    if has_env_gemini_key:
        llm_banner_status = f"<code>Live Gemini API ({gemini_model})</code> with Output Validation Guard (stateless, zero-hallucination verification)."
    else:
        llm_banner_status = f"<code>Live Gemini API ({gemini_model})</code> selected — awaiting <code>GEMINI_API_KEY</code> env var (strict mode: no fake fallback)."
else:
    llm_banner_status = "<code>Offline Template Mode</code> (Deterministic non-LLM summary)."

st.markdown(f"""
<div class="disclaimer-banner">
    <b>OFFLINE REPLAY & METHODOLOGY NOTICE</b><br>
    - <b>Traffic Source</b>: Held-out offline test dataset flow replay (NOT live production network tap).<br>
    - <b>IDS2018 Model</b>: Trained 100% within-dataset on IDS2018 benign traffic.<br>
    - <b>LLM Advisory Engine</b>: {llm_banner_status}<br>
    - <b>Detection Plane</b>: PyTorch DAE (41 to 32 to 16 to 8) + SRE + MAD thresholding (Single-flow: 0.4530 ms/flow; Batched 500: 0.0066 ms/flow).
</div>
""", unsafe_allow_html=True)

# Extract & Score Selected Flow
raw_flow = replay_pool[flow_idx]
true_label = flow_labels[flow_idx]

raw_flow_2d = raw_flow.reshape(1, -1)
norm_flow = scaler.transform(raw_flow_2d)
rec_flow = dae.reconstruct(norm_flow)
sre_score = float(sre_calc.compute_sre(norm_flow, rec_flow)[0])

is_anomaly = sre_score > calibrated_tau
decision_str = "ANOMALY DETECTED" if is_anomaly else "NORMAL (BENIGN)"

# Update Drift Monitor with recent window
recent_window = sre_calc.compute_sre(scaler.transform(X_test_b[:1000]), dae.reconstruct(scaler.transform(X_test_b[:1000])))
recent_window[0] = sre_score # insert current flow score
drift_monitor.buffer_ = []
drift_monitor.add_samples(recent_window)
is_drift, p_val, ks_stat = drift_monitor.detect_drift()
anomaly_ratio = float(np.mean(recent_window > calibrated_tau))

# Safety Gate Check (fresh evaluation for current window snapshot to avoid rerun cooldown artifacts)
window_gate = SafetyGate(max_anomaly_ratio=0.09, beta=0.2, cooldown_flows=500)
is_approved, new_tau, needs_review, gate_reason = window_gate.evaluate_adaptation(
    current_threshold=calibrated_tau,
    candidate_threshold=calibrated_tau,
    recent_sre_buffer=recent_window,
    current_flow_idx=flow_idx
)

# Top Metrics Bar
col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)

with col_m1:
    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
    st.metric("Current Flow SRE Score", f"{sre_score:.4f}")
    st.markdown("</div>", unsafe_allow_html=True)

with col_m2:
    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
    st.metric("Calibrated Threshold (tau)", f"{calibrated_tau:.4f}", f"k = {k_val:.1f}")
    st.markdown("</div>", unsafe_allow_html=True)

with col_m3:
    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
    if is_anomaly:
        st.markdown(f"Status<br><span class='badge-anomaly'>ANOMALY DETECTED</span>", unsafe_allow_html=True)
    else:
        st.markdown(f"Status<br><span class='badge-normal'>NORMAL (BENIGN)</span>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col_m4:
    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
    st.metric("True Flow Label", true_label)
    st.markdown("</div>", unsafe_allow_html=True)

with col_m5:
    st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
    if is_approved:
        st.markdown("<span class='badge-gate-normal'>GATE: NORMAL ADAPTATION</span>", unsafe_allow_html=True)
    elif needs_review:
        st.markdown("<span class='badge-gate-locked'>GATE: OPERATOR REVIEW REQUIRED</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='badge-gate-locked'>GATE: LOCKED (ATTACK POISONING)</span>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")

# Main Content Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 1. Detection Plane & Gauge",
    "📈 2. Drift & Safety Gate Monitor",
    "🔍 3. XAI Feature Attribution & TCP Bitmask",
    "🌐 4. MITRE ATT&CK RAG & Verification",
    "📑 5. Grounded LLM Advisory & Export"
])

# -----------------------------------------------------------------------------
# TAB 1: Detection Plane & SRE Gauge
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("Real-Time Flow SRE Score vs. Calibrated MAD Threshold (tau)")
    col_t1_1, col_t1_2 = st.columns([2, 1])
    
    with col_t1_1:
        # Progress Bar Representation of SRE relative to 2 * Threshold
        max_bar = max(calibrated_tau * 2.0, sre_score * 1.2)
        progress_val = min(1.0, float(sre_score / max_bar))
        st.write(f"**Anomaly Score Gauge** (Score: `{sre_score:.4f}` | Threshold `tau = {calibrated_tau:.4f}`)")
        st.progress(progress_val)
        
        st.info("SRE standardizes reconstruction errors using variance sigma_j^2 fitted on benign validation set val_a and caps outliers at the 99.9th percentile C_j.")

    with col_t1_2:
        st.markdown("#### Detection Plane Summary")
        st.write(f"- **Dataset**: `{ds_name.upper()}` (Seed {seed_choice})")
        st.write(f"- **Flow Index**: `{flow_idx}` of `{num_flows}`")
        st.write(f"- **Median SRE (val_b)**: `{med_val:.4f}`")
        st.write(f"- **MAD SRE (val_b)**: `{mad_val:.4f}`")
        st.write(f"- **Sensitivity Multiplier (k)**: `{k_val:.1f}`")
        st.write(f"- **Decision Rule**: `SRE({sre_score:.4f}) > tau({calibrated_tau:.4f})` -> **{decision_str}**")

# -----------------------------------------------------------------------------
# TAB 2: Distribution Shift & Safety Gate Monitor
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("Kolmogorov-Smirnov (KS) Distribution Shift & Safety Gate Protection")
    col_t2_1, col_t2_2 = st.columns([2, 1])
    
    with col_t2_1:
        # Plot rolling window scores
        df_window = pd.DataFrame({"Flow Index": np.arange(len(recent_window)), "SRE Score": recent_window})
        st.line_chart(df_window, x="Flow Index", y="SRE Score")
        st.caption("Sliding Window (W=1000) SRE Score Trajectory vs. Calibrated Threshold tau.")
        
    with col_t2_2:
        st.markdown("#### Safety Gate Diagnostics")
        st.write(f"- **Sliding Window Size (W)**: `1000 flows`")
        st.write(f"- **Current Anomaly Ratio**: `{anomaly_ratio * 100:.2f}%`")
        st.write(f"- **Max Allowed Anomaly Ratio**: `{safety_gate.max_anomaly_ratio * 100:.2f}%`")
        st.write(f"- **KS Distance (D_KS)**: `{ks_stat:.4f}`")
        st.write(f"- **KS p-value**: `{p_val:.4e}`")
        st.write(f"- **Drift Detected**: `{is_drift}`")
        
        st.markdown("#### Safety Gate Action")
        if is_approved:
            st.success(f"UPDATE APPROVED: {gate_reason}")
        elif needs_review:
            st.warning(f"OPERATOR REVIEW REQUIRED: {gate_reason}")
        else:
            st.error(f"THRESHOLD LOCKED: {gate_reason}")

# -----------------------------------------------------------------------------
# TAB 3: XAI Feature Attribution & TCP Bitmask Inspector
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("Explainable AI (XAI) Reconstruction Error Attribution & TCP Flag Inspector")
    col_t3_1, col_t3_2 = st.columns([1, 1])
    
    # Calculate feature contributions
    variances = sre_calc.feature_variances_ if sre_calc.feature_variances_ is not None else np.ones(len(DEFAULT_FEATURE_COLS))
    feat_contribs = (norm_flow[0] - rec_flow[0])**2 / (variances + 1e-8)
    if sre_calc.feature_caps_ is not None:
        feat_contribs = np.minimum(feat_contribs, sre_calc.feature_caps_)
    top_indices = np.argsort(feat_contribs)[::-1][:5]
    
    top_features_df = pd.DataFrame({
        "Feature Name": [DEFAULT_FEATURE_COLS[i] for i in top_indices],
        "Feature Value": [raw_flow[i] for i in top_indices],
        "SRE Contribution": [feat_contribs[i] for i in top_indices]
    })
    
    with col_t3_1:
        st.markdown("#### Top-5 Contributing Anomalous Features")
        st.bar_chart(top_features_df, x="Feature Name", y="SRE Contribution")
        st.dataframe(top_features_df, use_container_width=True)

    with col_t3_2:
        st.markdown("#### TCP Flag Bitmask & Behavioral Decoding")
        
        # Extract TCP flag feature index if present
        tcp_flag_val = 0
        if "TCP_FLAGS" in DEFAULT_FEATURE_COLS:
            idx_tcp = DEFAULT_FEATURE_COLS.index("TCP_FLAGS")
            tcp_flag_val = int(raw_flow[idx_tcp])
        elif "CLIENT_TCP_FLAGS" in DEFAULT_FEATURE_COLS:
            idx_tcp = DEFAULT_FEATURE_COLS.index("CLIENT_TCP_FLAGS")
            tcp_flag_val = int(raw_flow[idx_tcp])
            
        decoded_flags = decode_tcp_flags_bitmask(tcp_flag_val)
        st.write(f"- **Raw TCP Flags Bitmask**: `{tcp_flag_val}`")
        st.write(f"- **Decoded Flag Combination**: `{decoded_flags}`")
        
        # Generate domain behavioral sentence
        flow_dict = {DEFAULT_FEATURE_COLS[i]: raw_flow[i] for i in range(len(DEFAULT_FEATURE_COLS))}
        derived_res = get_derived_network_behavior(flow_dict)
        derived_behavior = derived_res['derived_summary']
        decoded_flags = derived_res['decoded_flags']
        
        b_gen = BehaviorSentenceGenerator(DEFAULT_FEATURE_COLS)
        attr_calc = FeatureAttributionCalculator(sre_calc, DEFAULT_FEATURE_COLS)
        attr_res = attr_calc.compute_attribution_single(norm_flow[0], rec_flow[0], top_k=5)
        b_summary = b_gen.generate_behavior_summary(norm_flow[0], attr_res)
        behavior_sentence = b_summary['behavior_sentence']
        
        st.markdown("#### Derived Network Behavioral Evidence")
        st.info(f"**Sentence**: \"{behavior_sentence}\"")
        st.write(f"- **Derived Pattern**: `{derived_behavior}`")

# -----------------------------------------------------------------------------
# TAB 4: MITRE ATT&CK Verification & Evidence Grounding
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("Precision-Gated MITRE ATT&CK Mapping & Evidence Verification")
    col_t4_1, col_t4_2 = st.columns([1, 1])

    # Evidence Verification Decision (strictly grounded in telemetry behavior, NEVER peeking at true_label)
    behavior_dict = {
        "behavior_sentence": behavior_sentence,
        "is_likely_benign_hint": not is_anomaly
    }
    rule_eval = verifier.evaluate_rule_candidate(behavior_dict)
    if not is_anomaly:
        rule_eval = dict(rule_eval)
        rule_eval['technique_name'] = 'Benign / No Attack Mapping Required'
        rule_eval['display_label'] = 'Benign / No Attack Mapping Required'
    is_verified = (rule_eval['status'] == 'ACCEPTED')
    verifier_reason = rule_eval['reason']

    mapped_ttp = rule_eval.get('candidate_id') or "ABSTAINED"
    ttp_name = rule_eval.get('technique_name', 'Unclassified Anomaly')
    mitre_meta = mitre_dict.get(mapped_ttp) if is_verified else None
    if not mitre_meta and is_verified:
        for t_id, t_obj in mitre_dict.items():
            if t_id.startswith(mapped_ttp):
                mitre_meta = t_obj
                break

    with col_t4_1:
        st.markdown("#### Precision-Gated MITRE ATT&CK Candidate")
        st.write(f"- **Candidate Display**: `{rule_eval.get('display_label', 'Unclassified Anomaly')}`")
        st.write(f"- **Verified Technique ID**: `{mapped_ttp}`")
        st.write(f"- **Classification**: **{ttp_name}**")
        st.write(f"- **Rule Test-Split Precision**: `{rule_eval.get('precision_str', '0.0%')}` (Display Policy $\\ge 50\\%$)")
        st.write(f"- **Behavioral Evidence Query**: \"{behavior_sentence}\"")
        if mitre_meta:
            st.write(f"- **MITRE Tactics**: `{', '.join(mitre_meta.get('tactics', []))}`")
            st.caption(mitre_meta.get('description', '')[:280] + "...")

    with col_t4_2:
        st.markdown("#### Evidence Verifier Decision")
        if not is_anomaly:
            st.markdown("<span class='badge-normal'>BENIGN FLOW: NO ALERTS GENERATED</span>", unsafe_allow_html=True)
            st.write("Flow is normal. MITRE ATT&CK mapping is unnecessary.")
        elif is_verified:
            st.markdown("<span class='badge-accepted'>VERDICT: ACCEPTED MAPPING</span>", unsafe_allow_html=True)
            st.success(f"Evidence match confirmed ({verifier_reason}). MITRE technique `{mapped_ttp}` is accepted.")
        else:
            st.markdown("<span class='badge-abstain'>VERDICT: ABSTAIN (UNCLASSIFIED ANOMALY)</span>", unsafe_allow_html=True)
            st.warning(f"Evidence verification failed ({verifier_reason}). System abstains to prevent unsupported security claims.")

# -----------------------------------------------------------------------------
# TAB 5: Grounded LLM Advisory & Incident Export
# -----------------------------------------------------------------------------
with tab5:
    st.subheader("Grounded Security Advisory Generator & SOC Export")

    if 'gemini_advisory_cache' not in st.session_state:
        st.session_state.gemini_advisory_cache = {}

    # Build Grounded Telemetry Payload (deliberately excludes true_label so LLM reasons from evidence only)
    top_attr_list = []
    for i in top_indices:
        feat_name = DEFAULT_FEATURE_COLS[i]
        feat_z = float(norm_flow[0][i])
        top_attr_list.append({
            "feature": feat_name,
            "group": next((f.get("group", "Telemetry") for f in attr_res.get("top_features", []) if f.get("feature") == feat_name), "Telemetry"),
            "raw_value": float(raw_flow[i]),
            "standardized_z_score": round(feat_z, 3),
            "sre_contribution": round(float(feat_contribs[i]), 4)
        })

    alert_context = {
        "flow_id": f"FLOW-{flow_idx}",
        "dataset": ds_name.upper(),
        "sre_score": round(sre_score, 4),
        "tau_base": round(calibrated_tau, 4),
        "sre_ratio": round(sre_score / calibrated_tau, 2) if calibrated_tau > 0 else 0.0,
        "is_anomaly": bool(is_anomaly),
        "decision": decision_str,
        "behavior_sentence": behavior_sentence,
        "derived_network_pattern": derived_behavior,
        "decoded_tcp_flags": decoded_flags,
        "candidate_info": rule_eval,
        "mitre_metadata": {
            "id": mitre_meta["id"],
            "name": mitre_meta["name"],
            "tactics": mitre_meta.get("tactics", []),
            "description": mitre_meta.get("description", "")[:400]
        } if mitre_meta else None,
        "top_attributions": top_attr_list
    }

    advisory_res = None
    advisory_output = None

    if llm_mode == "Gemini API (Live AI)":
        cache_key = f"{ds_name}:{seed_choice}:{selected_class}:{flow_idx}:{k_val:.1f}:{gemini_model}"
        col_run1, col_run2 = st.columns([1, 2])
        with col_run1:
            run_clicked = st.button("🚀 Generate Live Gemini Advisory", type="primary")
        with col_run2:
            auto_run = st.checkbox("Auto-run on flow change", value=False, help="Automatically calls Gemini when selecting a new flow (cached per flow).")

        if not has_env_gemini_key:
            st.error("GEMINI_API_KEY environment variable is not set. Set `GEMINI_API_KEY` in your environment before launching Streamlit. Strict mode is active: no fake/default answers are substituted.")
        else:
            if run_clicked or (auto_run and cache_key not in st.session_state.gemini_advisory_cache):
                with st.spinner(f"Calling real Gemini API ({gemini_model})..."):
                    live_service = LLMAdvisoryService(
                        provider="gemini",
                        model=gemini_model,
                        strict_live=True
                    )
                    res = live_service.generate_advisory_json(alert_context)
                if res.get("error") or res.get("advisory_json") is None:
                    st.error(f"Gemini API Error: {res.get('error', 'Unknown error')}")
                else:
                    st.session_state.gemini_advisory_cache[cache_key] = res

            advisory_res = st.session_state.gemini_advisory_cache.get(cache_key)
            if advisory_res is None and not run_clicked:
                st.info("Click **Generate Live Gemini Advisory** above to run real Gemini analysis on this flow's SRE & XAI telemetry.")
    else:
        st.markdown("> **Offline Template Mode**: Using deterministic local summary (no LLM API call made).")
        advisory_res = advisory_service.generate_advisory_json(alert_context)

    if advisory_res and advisory_res.get("advisory_json"):
        advisory_output = advisory_res["advisory_json"]

    col_t5_1, col_t5_2 = st.columns([2, 1])

    with col_t5_1:
        st.markdown("#### Security Incident Advisory Report")
        if advisory_output:
            src_tag = advisory_res.get("source", "unknown")
            guard_msg = advisory_res.get("guard_reason", "")
            if advisory_res.get("is_live_llm"):
                st.success(f"Live Response Source: `{src_tag}` | Output Guard: `{guard_msg}`")
            else:
                st.caption(f"Source: `{src_tag}` | Guard: `{guard_msg}`")

            st.markdown(f"**Incident Summary:** {advisory_output.get('incident_summary', '')}")
            st.markdown(f"**Evidence Analysis:** {advisory_output.get('evidence_analysis', '')}")
            st.markdown(f"**Possible Behavior:** {advisory_output.get('possible_behavior', '')}")
            mitre_out = advisory_output.get("mitre_mapping", {})
            st.markdown(
                f"**MITRE Mapping:** `{mitre_out.get('technique_id', 'ABSTAINED')}` — "
                f"{mitre_out.get('display_label', '')} (Precision: `{mitre_out.get('precision', '0.0%')}`)"
            )
            st.markdown("**Recommended Mitigations:**")
            for step in advisory_output.get("mitigation", []):
                st.markdown(f"- {step}")
            st.markdown(f"**Confidence:** `{advisory_output.get('confidence', 'LOW')}` | **Abstained:** `{advisory_output.get('abstained', True)}`")

            with st.expander("View Raw Verified JSON Payload"):
                st.json(advisory_output)
        else:
            st.write("No live advisory generated yet for this flow.")

    with col_t5_2:
        st.markdown("#### Analyst Export Tools")

        # Record Alert Log
        alert_record = {
            "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Dataset": ds_name.upper(),
            "Seed": seed_choice,
            "Flow_Index": flow_idx,
            "SRE_Score": round(sre_score, 4),
            "Threshold_Tau": round(calibrated_tau, 4),
            "Decision": decision_str,
            "True_Label": true_label,
            "MITRE_TTP": mapped_ttp if (is_anomaly and is_verified) else "ABSTAIN"
        }

        if st.button("Record Alert to Session Log"):
            st.session_state.alert_logs.append(alert_record)
            st.success("Alert logged successfully!")

        if st.session_state.alert_logs:
            df_logs = pd.DataFrame(st.session_state.alert_logs)
            csv_data = df_logs.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download CSV Alert Log",
                data=csv_data,
                file_name="soc_alert_log.csv",
                mime="text/csv"
            )

        # Download PDF Incident Report (Primary SOC Report Export)
        gate_label_str = "NORMAL ADAPTATION" if is_approved else ("OPERATOR REVIEW REQUIRED" if needs_review else "LOCKED (ATTACK POISONING)")
        pdf_bytes = generate_incident_pdf_bytes({
            "dataset": ds_name.upper(),
            "seed": seed_choice,
            "flow_idx": flow_idx,
            "true_label": true_label,
            "sre_score": sre_score,
            "tau_base": calibrated_tau,
            "sre_ratio": sre_score / calibrated_tau if calibrated_tau > 0 else 0.0,
            "k_val": k_val,
            "is_anomaly": is_anomaly,
            "decision": decision_str,
            "gate_status": gate_label_str,
            "ks_stat": ks_stat,
            "p_val": p_val,
            "behavior_sentence": behavior_sentence,
            "decoded_flags": decoded_flags,
            "derived_pattern": derived_behavior,
            "top_attributions": top_attr_list,
            "candidate_info": rule_eval,
            "mapped_ttp": mapped_ttp if (is_anomaly and is_verified) else "ABSTAINED",
            "mitre_metadata": alert_context.get("mitre_metadata"),
            "advisory_res": advisory_res,
        })
        st.download_button(
            label="📄 Download PDF Incident Report",
            data=pdf_bytes,
            file_name=f"incident_report_{ds_name}_flow_{flow_idx}.pdf",
            mime="application/pdf",
            type="primary"
        )

        # Download Markdown Incident Report
        advisory_section = ""
        if advisory_output:
            mit_bullets = "\n".join([f"- {m}" for m in advisory_output.get("mitigation", [])])
            advisory_section = f"""
## AI Security Advisory ({advisory_res.get('source', 'template')})
- **Summary**: {advisory_output.get('incident_summary', '')}
- **Evidence Analysis**: {advisory_output.get('evidence_analysis', '')}
- **Possible Behavior**: {advisory_output.get('possible_behavior', '')}
- **Confidence**: {advisory_output.get('confidence', '')} | **Abstained**: {advisory_output.get('abstained', '')}

### Mitigations
{mit_bullets}
"""
        md_report = f"""# Security Incident Advisory Report
**Generated**: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}  
**Dataset Benchmark**: {ds_name.upper()} (Seed {seed_choice})  
**Flow Index**: {flow_idx} | **True Label**: {true_label}  

## Detection Metrics
- **SRE Anomaly Score**: {sre_score:.4f}
- **Calibrated Threshold (tau)**: {calibrated_tau:.4f} (k={k_val:.1f})
- **Detection Decision**: {decision_str}

## Evidence Analysis
- **Top Feature**: {DEFAULT_FEATURE_COLS[top_indices[0]]} (Value: {raw_flow[top_indices[0]]})
- **TCP Flag Bitmask**: {decoded_flags}
- **Behavior Summary**: "{behavior_sentence}"

## MITRE ATT&CK Mapping
- **Status**: {"ACCEPTED (" + mapped_ttp + ")" if (is_anomaly and is_verified) else "ABSTAIN (Unclassified Anomaly)"}
- **Verification Details**: {verifier_reason}
{advisory_section}
---
*Generated by Super SOC Analyst Dashboard ({advisory_res.get('source', llm_mode) if advisory_res else llm_mode})*
"""
        st.download_button(
            label="Export Markdown Incident Report",
            data=md_report.encode('utf-8'),
            file_name=f"incident_report_flow_{flow_idx}.md",
            mime="text/markdown"
        )
