import io
import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable


def _safe(val, max_len=None):
    """Escape XML special characters and optionally trim long text for clean tables."""
    if val is None:
        return "N/A"
    text = str(val).strip()
    if max_len and len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return escape(text)


def generate_incident_pdf_bytes(report_data):
    """
    Generates a concise, single-page, table-focused NIDS SOC Report as in-memory PDF bytes.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
        title="NIDS Incident Report",
        author="Self-Supervised NIDS SOC Dashboard",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SimpleTitle",
        parent=styles["Heading1"],
        fontSize=15,
        leading=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=2,
    )
    meta_style = ParagraphStyle(
        "SimpleMeta",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#475569"),
        spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        "SimpleHeading",
        parent=styles["Heading2"],
        fontSize=10.5,
        leading=13,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=7,
        spaceAfter=3,
    )
    cell_style = ParagraphStyle(
        "SimpleCell",
        parent=styles["Normal"],
        fontSize=8.3,
        leading=11,
        textColor=colors.HexColor("#1E293B"),
    )
    cell_bold = ParagraphStyle(
        "SimpleCellBold",
        parent=cell_style,
        fontName="Helvetica-Bold",
    )

    story = []

    is_anomaly = bool(report_data.get("is_anomaly", False))
    dataset = report_data.get("dataset", "UNSW")
    seed = report_data.get("seed", 42)
    flow_idx = report_data.get("flow_idx", 0)
    true_label = report_data.get("true_label", "Unknown")
    generated_at = report_data.get("generated_at") or datetime.datetime.now().strftime("%Y-%m-%d %H:%M IST")

    sre_score = float(report_data.get("sre_score", 0.0))
    tau = float(report_data.get("tau_base", 0.0))
    ratio = float(report_data.get("sre_ratio", sre_score / tau if tau > 0 else 0.0))
    k_val = float(report_data.get("k_val", 4.5))
    decision_str = report_data.get("decision", "ANOMALY DETECTED" if is_anomaly else "NORMAL (BENIGN)")
    gate_status = report_data.get("gate_status", "NORMAL ADAPTATION")
    ks_stat = float(report_data.get("ks_stat", 0.0))
    p_val = float(report_data.get("p_val", 1.0))

    # Header
    story.append(Paragraph("NIDS Security Incident Summary Report", title_style))
    story.append(Paragraph(
        f"Dataset: <b>{_safe(dataset)}</b> (Seed {_safe(seed)}) &nbsp;|&nbsp; "
        f"Flow ID: <b>FLOW-{_safe(flow_idx)}</b> &nbsp;|&nbsp; "
        f"True Label: <b>{_safe(true_label)}</b> &nbsp;|&nbsp; "
        f"Generated: {_safe(generated_at)}",
        meta_style,
    ))
    story.append(HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#CBD5E1"), spaceAfter=6))

    # Table 1: Detection & Drift Metrics
    story.append(Paragraph("1. Detection & Safety Gate Metrics", heading_style))
    verdict_color = colors.HexColor("#991B1B") if is_anomaly else colors.HexColor("#166534")
    t1_rows = [
        ["Parameter", "Result", "Parameter", "Result"],
        ["Verdict", decision_str, "SRE Score", f"{sre_score:.4f}"],
        ["Threshold (tau)", f"{tau:.4f} (k={k_val:.1f})", "SRE / tau Ratio", f"{ratio:.2f}x"],
        ["Safety Gate", gate_status, "KS Drift Stat", f"D={ks_stat:.4f} (p={p_val:.2e})"],
        ["TCP Flags", str(report_data.get("decoded_flags", "NONE")), "Behavior Pattern", _safe(report_data.get("derived_pattern", "N/A"), 42)],
    ]
    t1 = Table(t1_rows, colWidths=[1.4 * inch, 2.3 * inch, 1.4 * inch, 2.3 * inch])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.3),
        ("BACKGROUND", (0, 1), (0, -1), colors.HexColor("#F1F5F9")),
        ("BACKGROUND", (2, 1), (2, -1), colors.HexColor("#F1F5F9")),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 1), (2, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (1, 1), (1, 1), verdict_color),
        ("FONTNAME", (1, 1), (1, 1), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t1)

    # Table 2: Top-5 XAI Features
    story.append(Paragraph("2. Top-5 Contributing Features (XAI)", heading_style))
    top_attrs = report_data.get("top_attributions", [])
    t2_rows = [["Rank", "Feature Name", "Group", "Raw Value", "Z-Score", "SRE Contribution"]]
    if top_attrs:
        for idx, item in enumerate(top_attrs[:5], 1):
            t2_rows.append([
                str(idx),
                str(item.get("feature", "")),
                str(item.get("group", "Telemetry")),
                f"{float(item.get('raw_value', 0.0)):.4g}",
                f"{float(item.get('standardized_z_score', 0.0)):+.2f}",
                f"{float(item.get('sre_contribution', 0.0)):.4f}",
            ])
    else:
        t2_rows.append(["-", "No feature attribution data", "-", "-", "-", "-"])

    t2 = Table(t2_rows, colWidths=[0.45 * inch, 2.35 * inch, 1.2 * inch, 1.05 * inch, 1.0 * inch, 1.35 * inch])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ALIGN", (0, 0), (0, -1), "CENTER"),
        ("ALIGN", (3, 1), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t2)

    # Table 3: MITRE & AI Advisory Summary
    story.append(Paragraph("3. MITRE Verification & AI Advisory Summary", heading_style))
    cand_info = report_data.get("candidate_info", {}) or {}
    mitre_status = cand_info.get("status", "ABSTAINED")
    mapped_ttp = report_data.get("mapped_ttp", cand_info.get("candidate_id") or "ABSTAINED")
    display_label = cand_info.get("display_label", "Benign / No Attack Mapping Required" if not is_anomaly else "Unclassified Anomaly")
    prec_str = cand_info.get("precision_str", "0.0%")

    adv_res = report_data.get("advisory_res") or {}
    adv_json = adv_res.get("advisory_json") if isinstance(adv_res, dict) else None

    if adv_json:
        ai_source = f"{adv_res.get('source', 'unknown')} ({adv_res.get('guard_reason', 'Verified')})"
        summary_txt = _safe(adv_json.get("incident_summary", ""), 220)
        behavior_txt = _safe(adv_json.get("possible_behavior", ""), 180)
        conf_txt = f"{adv_json.get('confidence', 'LOW')} | Abstained: {adv_json.get('abstained', True)}"
        mit_list = adv_json.get("mitigation", []) or []
        action_txt = "<br/>".join([f"&bull; {_safe(m, 110)}" for m in mit_list[:3]]) or "No action required."
    else:
        ai_source = "Live AI not generated yet (click 'Generate Live Gemini Advisory')"
        summary_txt = _safe(report_data.get("behavior_sentence", "N/A"), 200)
        behavior_txt = _safe(report_data.get("derived_pattern", "N/A"), 150)
        conf_txt = "N/A"
        action_txt = "Generate Live Gemini Advisory before exporting if AI steps are needed."

    t3_rows = [
        [Paragraph("Field", ParagraphStyle("TH", parent=cell_bold, textColor=colors.white)),
         Paragraph("Summary", ParagraphStyle("TH2", parent=cell_bold, textColor=colors.white))],
        [Paragraph("MITRE Verdict", cell_bold),
         Paragraph(f"<b>{_safe(mitre_status)}</b> — {_safe(mapped_ttp)} ({_safe(display_label)}, Precision: {_safe(prec_str)})", cell_style)],
        [Paragraph("AI Engine", cell_bold), Paragraph(_safe(ai_source), cell_style)],
        [Paragraph("Incident Summary", cell_bold), Paragraph(summary_txt, cell_style)],
        [Paragraph("Behavior", cell_bold), Paragraph(behavior_txt, cell_style)],
        [Paragraph("Confidence", cell_bold), Paragraph(_safe(conf_txt), cell_style)],
        [Paragraph("Key Actions", cell_bold), Paragraph(action_txt, cell_style)],
    ]
    t3 = Table(t3_rows, colWidths=[1.45 * inch, 5.95 * inch])
    t3.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("BACKGROUND", (0, 1), (0, -1), colors.HexColor("#F1F5F9")),
        ("ROWBACKGROUNDS", (1, 1), (1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t3)

    doc.build(story)
    return buffer.getvalue()
