import pytest
import numpy as np
from src.explanation.evidence_verifier import EvidenceVerifier
from src.advisory.advisory_generator import SecurityAdvisoryGenerator
from src.pipeline.alert_pipeline import NIDSAlertPipeline

def test_evidence_verifier_precision_filtering():
    verifier = EvidenceVerifier(min_precision=0.50, dataset="unsw")

    # 1. Under reconciled correct/all-accepted UNSW test precision, T1498 = 13.6% (<50% policy) -> ABSTAINED with candidate label
    dos_behavior = {
        'behavior_sentence': 'volume features far above benign median (z=+10.2); TCP flags network activity below normal',
        'is_likely_benign_hint': False
    }
    dos_res = verifier.evaluate_rule_candidate(dos_behavior)
    assert dos_res['status'] == 'ABSTAINED'
    assert dos_res['candidate_id'] is None
    assert dos_res['proposed_candidate_id'] == 'T1498'
    assert '13.6%' in dos_res['precision_str']
    assert 'candidate T1498 (precision 13.6%)' == dos_res['display_label']

    # 2. Reconnaissance rule (T1046 precision = 45.2% < 50%) -> ABSTAINED with candidate label
    recon_behavior = {
        'behavior_sentence': 'retransmission features moderately above benign median (z=+2.1); duration network activity above normal',
        'is_likely_benign_hint': False
    }
    recon_res = verifier.evaluate_rule_candidate(recon_behavior)
    assert recon_res['status'] == 'ABSTAINED'
    assert recon_res['candidate_id'] is None
    assert '45.2%' in recon_res['precision_str']
    assert 'candidate T1046 (precision 45.2%)' == recon_res['display_label']

    # 3. Benign FP hint -> ABSTAINED
    benign_behavior = {
        'behavior_sentence': 'volume features moderately above benign median (z=+1.8)',
        'is_likely_benign_hint': True
    }
    benign_res = verifier.evaluate_rule_candidate(benign_behavior)
    assert benign_res['status'] == 'ABSTAINED'
    assert benign_res['candidate_id'] is None

    # 4. Verify IDS2018 T1498 precision = 40.5% (< 50%)
    verifier_ids = EvidenceVerifier(min_precision=0.50, dataset="ids2018")
    ids_res = verifier_ids.evaluate_rule_candidate(dos_behavior)
    assert ids_res['status'] == 'ABSTAINED'
    assert ids_res['display_label'] == 'candidate T1498 (precision 40.5%)'

def test_security_advisory_generator_template():
    gen = SecurityAdvisoryGenerator(provider="none")
    ctx = {
        'flow_id': 'TEST-FLOW-001',
        'sre_score': 15.42,
        'tau_base': 2.0522,
        'sre_ratio': 7.51,
        'behavior_sentence': 'volume features far above benign median (z=+12.4)',
        'candidate_info': {
            'status': 'ACCEPTED',
            'display_label': 'T1498 - Direct Network Flood (Precision: 84.6%)',
            'precision_str': '84.6%'
        },
        'mitre_metadata': {
            'id': 'T1498',
            'name': 'Direct Network Flood',
            'tactics': ['Impact'],
            'description': 'High volume flood traffic target exhaustion.'
        }
    }
    adv_md = gen.generate_advisory(ctx)
    assert 'Security Advisory Report' in adv_md
    assert 'CRITICAL' in adv_md
    assert 'T1498' in adv_md
    assert '84.6%' in adv_md

def test_alert_pipeline_mock_flow():
    pipeline = NIDSAlertPipeline()
    # Mock pipeline fitting
    pipeline.scaler.fit(np.zeros((10, 41), dtype=np.float32))
    pipeline.sre_calc.feature_variances_ = np.ones(41)
    pipeline.sre_calc.feature_caps_ = np.full(41, 100.0)
    pipeline.is_fitted = True

    dummy_flow = np.random.randn(41).astype(np.float32)
    alert = pipeline.process_flow(dummy_flow, flow_id="FLOW-TEST", true_class="DoS")

    assert alert['flow_id'] == "FLOW-TEST"
    assert 'sre_score' in alert
    assert 'behavior_sentence' in alert
    assert 'candidate_info' in alert
    assert 'security_advisory_md' in alert


def test_llm_advisory_service_strict_live_gemini_no_fake_fallback(monkeypatch):
    from src.llm.advisory_service import LLMAdvisoryService
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    svc = LLMAdvisoryService(provider="gemini", strict_live=True)
    res = svc.generate_advisory_json({
        'sre_score': 12.5,
        'tau_base': 2.0522,
        'is_anomaly': True,
        'behavior_sentence': 'volume features far above benign median',
        'candidate_info': {'status': 'ACCEPTED', 'candidate_id': 'T1498', 'display_label': 'T1498', 'precision_str': '84.6%'}
    })
    assert res['is_live_llm'] is False
    assert res['advisory_json'] is None
    assert res['source'] == 'error'
    assert 'GEMINI_API_KEY' in res['error']


def test_llm_guard_rejects_technique_outside_verified_set():
    from src.llm.advisory_service import LLMAdvisoryService
    svc = LLMAdvisoryService(provider="none")
    ctx = {
        'sre_score': 14.0,
        'tau_base': 2.0522,
        'is_anomaly': True,
        'behavior_sentence': 'volume features far above benign median',
        'candidate_info': {'status': 'ABSTAINED', 'candidate_id': None, 'display_label': 'Unclassified Anomaly', 'precision_str': '0.0%'}
    }
    hallucinated_raw = '{"incident_summary": "Looks like T1046 scan.", "evidence_analysis": "High volume", "mitre_mapping": {"technique_id": "ABSTAINED"}, "mitigation": ["Check"], "confidence": "LOW", "abstained": true}'
    out, triggered, reason = svc.validate_output_guard(hallucinated_raw, ctx)
    assert triggered is True
    assert "T1046" in reason
    assert out['abstained'] is True


def test_generate_incident_pdf_bytes():
    from src.advisory.pdf_report import generate_incident_pdf_bytes
    pdf_bytes = generate_incident_pdf_bytes({
        'dataset': 'UNSW',
        'seed': 42,
        'flow_idx': 0,
        'true_label': 'DoS',
        'sre_score': 17.4903,
        'tau_base': 1.9834,
        'sre_ratio': 8.82,
        'k_val': 4.5,
        'is_anomaly': True,
        'decision': 'ANOMALY DETECTED',
        'gate_status': 'NORMAL ADAPTATION',
        'ks_stat': 0.012,
        'p_val': 0.99,
        'behavior_sentence': 'volume features far above benign median',
        'decoded_flags': 'SYN+ACK',
        'derived_pattern': 'High volume TCP stream',
        'top_attributions': [
            {'feature': 'MIN_IP_PKT_LEN', 'group': 'Packet Sizes', 'raw_value': 40.0, 'standardized_z_score': -0.5, 'sre_contribution': 12.1}
        ],
        'candidate_info': {
            'status': 'ACCEPTED',
            'candidate_id': 'T1498',
            'display_label': 'T1498 - Direct Network Flood (Precision: 84.6%)',
            'precision_str': '84.6%',
            'reason': 'Rule precision meets >= 50% threshold'
        },
        'advisory_res': {
            'source': 'gemini:gemini-3.5-flash-lite',
            'guard_reason': 'Passed output validation guard',
            'advisory_json': {
                'incident_summary': 'Test summary with <angle> & ampersand.',
                'evidence_analysis': 'High SRE contribution on MIN_IP_PKT_LEN.',
                'possible_behavior': 'Volumetric flood.',
                'mitigation': ['Verify active sockets', 'Apply rate limiting'],
                'confidence': 'HIGH',
                'abstained': False
            }
        }
    })
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500



