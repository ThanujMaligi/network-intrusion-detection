import numpy as np

def decode_tcp_flags_bitmask(flag_val):
    """
    Binding Rule C3 & Phase 5: Decodes raw integer TCP flags bitmask into exact individual flag names.
    1 = FIN, 2 = SYN, 4 = RST, 8 = PSH, 16 = ACK, 32 = URG.
    24 = PSH + ACK, 18 = SYN + ACK, 20 = RST + ACK, 2 = SYN.
    """
    try:
        val = int(flag_val)
    except (ValueError, TypeError):
        return "NONE"

    if val <= 0:
        return "NONE"

    flags = []
    if val & 1:
        flags.append("FIN")
    if val & 2:
        flags.append("SYN")
    if val & 4:
        flags.append("RST")
    if val & 8:
        flags.append("PSH")
    if val & 16:
        flags.append("ACK")
    if val & 32:
        flags.append("URG")

    if not flags:
        return f"OTHER({val})"
    return "+".join(flags)

def get_derived_network_behavior(row_dict):
    """
    Computes derived behaviors:
    - SYN without ACK (connection initiation without completion)
    - RST present (connection reset)
    - Throughput / packet rate indicators
    """
    tcp_flag = row_dict.get('TCP_FLAGS', 0)
    in_pkts = row_dict.get('IN_PKTS', 0)
    in_bytes = row_dict.get('IN_BYTES', 0)
    duration = row_dict.get('FLOW_DURATION_MILLISECONDS', 0)

    decoded_flags = decode_tcp_flags_bitmask(tcp_flag)
    
    derived_behaviors = []
    
    if "SYN" in decoded_flags and "ACK" not in decoded_flags:
        derived_behaviors.append("connection initiation without completion")
    if "RST" in decoded_flags:
        derived_behaviors.append("abrupt connection reset (RST present)")
    if duration <= 10 and in_pkts > 5:
        derived_behaviors.append("high packet rate during very short flow duration")
    if in_pkts > 0 and (in_bytes / max(1, in_pkts)) < 64:
        derived_behaviors.append("small average packet payload size")

    return {
        'decoded_flags': decoded_flags,
        'derived_behaviors': derived_behaviors,
        'derived_summary': "; ".join(derived_behaviors) if derived_behaviors else "standard TCP behavior"
    }
