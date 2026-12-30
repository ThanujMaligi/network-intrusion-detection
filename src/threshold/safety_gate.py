import numpy as np

class SafetyGate:
    def __init__(self, max_anomaly_ratio=0.09, beta=0.2, cooldown_flows=500,
                 hard_max_threshold=None, review_trigger_count=5):
        self.max_anomaly_ratio = max_anomaly_ratio
        self.beta = beta
        self.cooldown_flows = cooldown_flows
        self.hard_max_threshold = hard_max_threshold
        self.review_trigger_count = review_trigger_count
        self.last_accepted_flow_idx = -999999
        self.consecutive_rejections_count = 0

    def evaluate_adaptation(self, current_threshold, candidate_threshold, recent_sre_buffer, current_flow_idx=0):
        """
        Simplified Safety Gate:
        0. Cooldown check: current_flow_idx - last_accepted_flow_idx >= cooldown_flows.
        1. Label-free anomaly ratio check: mean(recent_sre_buffer > current_threshold) <= max_anomaly_ratio.
        2. Hard Cap Ceiling: candidate <= hard_max_threshold (2 * base_threshold).
        3. Needs Review Alert: Triggers if drift persists and gate rejects N=5 consecutive times.
        """
        # Cooldown check
        if (current_flow_idx - self.last_accepted_flow_idx) < self.cooldown_flows:
            return False, current_threshold, False, f"REJECTED: Cooldown active ({current_flow_idx - self.last_accepted_flow_idx} < {self.cooldown_flows} flows)"

        sre_arr = np.array(recent_sre_buffer, dtype=np.float64)
        
        # 100% Label-Free Anomaly Ratio (SRE > current_threshold)
        anomaly_preds = (sre_arr > current_threshold).astype(int)
        anomaly_ratio = float(np.mean(anomaly_preds)) if len(sre_arr) > 0 else 0.0

        # Check 1: Anomaly Ratio Cutoff
        if anomaly_ratio > self.max_anomaly_ratio:
            self.consecutive_rejections_count += 1
            needs_review = (self.consecutive_rejections_count >= self.review_trigger_count)
            review_msg = " [NEEDS REVIEW ALERT: Persistent drift rejected N>=5 times]" if needs_review else ""
            return False, current_threshold, needs_review, f"REJECTED: High SRE anomaly ratio ({anomaly_ratio:.1%} > {self.max_anomaly_ratio:.1%}){review_msg}"

        # Passed Check 1 & Cooldown: Update threshold
        new_threshold = (1.0 - self.beta) * current_threshold + self.beta * candidate_threshold

        # Hard Ceiling Cap (tau <= 2 * tau_base)
        if self.hard_max_threshold is not None and new_threshold > self.hard_max_threshold:
            new_threshold = self.hard_max_threshold
            self.last_accepted_flow_idx = current_flow_idx
            self.consecutive_rejections_count = 0
            return True, float(new_threshold), False, f"APPROVED (HARD CAPPED): Updated threshold to 2x base ceiling ({new_threshold:.4f})"

        self.last_accepted_flow_idx = current_flow_idx
        self.consecutive_rejections_count = 0
        return True, float(new_threshold), False, f"APPROVED: Smoothly updated threshold to {new_threshold:.4f}"
