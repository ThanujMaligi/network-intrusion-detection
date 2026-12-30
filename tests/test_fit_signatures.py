import inspect
import pytest

from src.preprocessing.scaler import NetFlowScaler
from src.models.sre_calculator import SRECalculator
from src.threshold.mad_threshold import MADThreshold
from src.threshold.safety_gate import SafetyGate
from src.models.dae_model import DenoisingAutoencoder

def test_fit_functions_have_no_label_arguments():
    """
    Binding Rule G2: Automated test verifying that fit and calibration methods
    for Scaler, SRE, MAD Threshold, Safety Gate, and DAE accept NO label arguments
    (e.g., 'y', 'labels', 'y_train', 'target', 'attack').
    """
    forbidden_param_names = {'y', 'label', 'labels', 'y_train', 'y_val', 'target', 'attack', 'attack_label'}

    # 1. NetFlowScaler.fit
    sig_scaler = inspect.signature(NetFlowScaler.fit)
    scaler_params = set(sig_scaler.parameters.keys())
    assert scaler_params.isdisjoint(forbidden_param_names), f"NetFlowScaler.fit contains forbidden label arguments: {scaler_params & forbidden_param_names}"

    # 2. SRECalculator.fit_benign_variances
    sig_sre = inspect.signature(SRECalculator.fit_benign_variances)
    sre_params = set(sig_sre.parameters.keys())
    assert sre_params.isdisjoint(forbidden_param_names), f"SRECalculator.fit_benign_variances contains forbidden label arguments: {sre_params & forbidden_param_names}"

    # 3. MADThreshold.fit
    sig_mad = inspect.signature(MADThreshold.fit)
    mad_params = set(sig_mad.parameters.keys())
    assert mad_params.isdisjoint(forbidden_param_names), f"MADThreshold.fit contains forbidden label arguments: {mad_params & forbidden_param_names}"

    # 4. SafetyGate.evaluate_adaptation
    sig_gate = inspect.signature(SafetyGate.evaluate_adaptation)
    gate_params = set(sig_gate.parameters.keys())
    assert gate_params.isdisjoint(forbidden_param_names), f"SafetyGate.evaluate_adaptation contains forbidden label arguments: {gate_params & forbidden_param_names}"

    # 5. DenoisingAutoencoder.fit_with_early_stopping
    sig_dae = inspect.signature(DenoisingAutoencoder.fit_with_early_stopping)
    dae_params = set(sig_dae.parameters.keys())
    assert dae_params.isdisjoint(forbidden_param_names), f"DAE.fit_with_early_stopping contains forbidden label arguments: {dae_params & forbidden_param_names}"
