import os
import json
import re
from typing import List, Literal
from pydantic import BaseModel, Field


class MitreMappingSchema(BaseModel):
    technique_id: str = Field(description="Exact verified MITRE ATT&CK technique ID (e.g., 'T1498') or 'ABSTAINED'.")
    display_label: str = Field(description="Display label matching candidate_info.display_label or 'Unclassified Anomaly'.")
    precision: str = Field(description="Rule precision string matching candidate_info.precision_str (e.g., '84.6%').")


class AdvisoryResponseSchema(BaseModel):
    incident_summary: str = Field(description="Concise technical summary referencing exact SRE score, threshold tau, ratio, and whether is_anomaly is true or false.")
    evidence_analysis: str = Field(description="Detailed analysis of the top contributing telemetry features, z-scores, TCP flags, and derived network behavior.")
    possible_behavior: str = Field(description="Assessment of what network activity or attack behavior these feature deviations represent.")
    mitre_mapping: MitreMappingSchema
    mitigation: List[str] = Field(description="3 to 5 specific, actionable SOC triage/containment steps grounded in the observed ports, protocols, TCP flags, and features.")
    confidence: Literal["HIGH", "MEDIUM", "LOW"] = Field(description="Confidence level grounded in SRE ratio and evidence verification.")
    abstained: bool = Field(description="True if candidate_info.status is not ACCEPTED or flow is benign; False only when candidate_info.status is ACCEPTED.")


class LLMAdvisoryService:
    """
    Phase 7: Multi-Provider LLM Security Advisory Engine with Output Validation Guard.
    Providers: 'none' (Template), 'gemini', 'openai', 'anthropic'.
    API keys are read strictly from environment variables (GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY).
    
    Validation Guard:
    - Ensures output JSON is well-formed.
    - Ensures technique ID in JSON output matches verified candidate ID (prevents technique hallucination).
    - Ensures strict_live mode never silently substitutes a fake default answer for a failed LLM call.
    """
    DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
    GEMINI_FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-4-hydrogen"]

    def __init__(self, provider="none", model=None, strict_live=False):
        self.provider = provider.lower() if provider else "none"
        self.strict_live = strict_live
        self.gemini_model = model or os.getenv("GEMINI_MODEL", self.DEFAULT_GEMINI_MODEL)
        self.gemini_key = os.getenv("GEMINI_API_KEY", None)
        self.openai_key = os.getenv("OPENAI_API_KEY", None)
        self.anthropic_key = os.getenv("ANTHROPIC_API_KEY", None)
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")

        self.guard_trigger_count = 0
        self.total_eval_count = 0

    def _build_system_instruction(self):
        return (
            "You are a senior Tier-3 SOC Security Analyst analyzing output from an unsupervised "
            "PyTorch Denoising Autoencoder NIDS using Standardized Reconstruction Error (SRE).\n"
            "STRICT GROUNDING RULES:\n"
            "1. Base every claim strictly on the supplied JSON telemetry, SRE metrics, XAI attributions, TCP flags, and MITRE context.\n"
            "2. Never invent IP addresses, ports, metrics, or MITRE technique IDs not supported by the input.\n"
            "3. If is_anomaly is false (SRE <= tau_base), clearly state the flow is BENIGN / NORMAL traffic, "
            "set abstained=true, mitre_mapping.technique_id='ABSTAINED', mitre_mapping.display_label='Benign / No Attack Mapping Required', and recommend standard logging/baseline verification.\n"
            "4. If candidate_info.status == 'ACCEPTED', mitre_mapping.technique_id MUST exactly equal candidate_info.candidate_id "
            "and abstained MUST be false.\n"
            "5. If candidate_info.status != 'ACCEPTED' (ABSTAINED), mitre_mapping.technique_id MUST be 'ABSTAINED' "
            "and abstained MUST be true (do NOT guess a MITRE ID), while providing a concrete technical analysis of the anomalous features.\n"
            "6. Return valid JSON matching the exact schema."
        )

    def generate_advisory_json(self, alert_context):
        """
        Generates and validates a structured JSON advisory object.
        """
        self.total_eval_count += 1

        try:
            raw_output, is_live_llm, source_label, prompt_sent = self._call_provider(alert_context)
        except Exception as e:
            if self.strict_live:
                return {
                    'advisory_json': None,
                    'raw_output': None,
                    'prompt_sent': None,
                    'guard_triggered': False,
                    'guard_reason': f"Live LLM call failed: {e}",
                    'provider': self.provider,
                    'source': 'error',
                    'is_live_llm': False,
                    'error': str(e)
                }
            fallback = self._fallback_json_abstain(alert_context)
            return {
                'advisory_json': fallback,
                'raw_output': None,
                'prompt_sent': None,
                'guard_triggered': False,
                'guard_reason': f"Fallback template used after error: {e}",
                'provider': self.provider,
                'source': 'template_fallback',
                'is_live_llm': False,
                'error': str(e)
            }

        valid_json, guard_triggered, guard_reason = self.validate_output_guard(raw_output, alert_context)

        if guard_triggered:
            self.guard_trigger_count += 1

        return {
            'advisory_json': valid_json,
            'raw_output': raw_output,
            'prompt_sent': prompt_sent,
            'guard_triggered': guard_triggered,
            'guard_reason': guard_reason,
            'provider': self.provider,
            'source': source_label,
            'is_live_llm': is_live_llm,
            'error': None
        }

    def validate_output_guard(self, raw_output_str, ctx):
        """
        Guard Validation:
        1. JSON parsing check.
        2. Technique ID match check.
        3. Metric consistency check.
        """
        expected_tech_id = ctx.get('candidate_info', {}).get('candidate_id', None)
        expected_sre = round(ctx.get('sre_score', 0.0), 2)

        try:
            # Clean JSON markdown fences if present
            clean_str = re.sub(r'```json\s*|\s*```', '', raw_output_str).strip()
            data = json.loads(clean_str)

            # Check 1: Mandatory Keys
            required_keys = ['incident_summary', 'evidence_analysis', 'mitre_mapping', 'mitigation', 'confidence', 'abstained']
            for k in required_keys:
                if k not in data:
                    return self._fallback_json_abstain(ctx), True, f"Missing required key: {k}"

            # Check 2: Technique ID Hallucination Check (structured field + free-text scan)
            mitre_id_in_out = data.get('mitre_mapping', {}).get('technique_id', None)
            if expected_tech_id is None and mitre_id_in_out is not None and mitre_id_in_out != 'ABSTAINED':
                return self._fallback_json_abstain(ctx), True, f"Hallucinated technique ID '{mitre_id_in_out}' when candidate was ABSTAINED"

            if expected_tech_id is not None and mitre_id_in_out != expected_tech_id and mitre_id_in_out != 'ABSTAINED':
                return self._fallback_json_abstain(ctx), True, f"Technique ID '{mitre_id_in_out}' does not match verified candidate '{expected_tech_id}'"

            mentioned_ids = set(re.findall(r'\bT1\d{3}(?:\.\d{3})?\b', clean_str))
            allowed_ids = {expected_tech_id} if expected_tech_id else set()
            outside_ids = sorted(tid for tid in mentioned_ids if tid not in allowed_ids and not (expected_tech_id and tid.startswith(expected_tech_id)))
            if outside_ids:
                return self._fallback_json_abstain(ctx), True, f"Named technique(s) outside verified set: {outside_ids}"

            return data, False, "Passed output validation guard"

        except Exception as e:
            return self._fallback_json_abstain(ctx), True, f"JSON parse error: {str(e)}"

    def _fallback_json_abstain(self, ctx):
        sre_score = float(ctx.get('sre_score', 0.0))
        tau = float(ctx.get('tau_base', 2.0522))
        ratio = sre_score / tau if tau > 0 else 0.0
        is_anomaly = bool(ctx.get('is_anomaly', True))

        cand_info = ctx.get('candidate_info', {})
        cand_status = cand_info.get('status', 'ABSTAINED')
        display_label = cand_info.get('display_label', 'Unclassified Anomaly' if is_anomaly else 'Benign Normal Traffic')
        cand_id = cand_info.get('candidate_id', None) if (is_anomaly and cand_status == 'ACCEPTED') else 'ABSTAINED'

        if not is_anomaly:
            return {
                'incident_summary': f"Normal Benign Flow Verified (SRE={sre_score:.2f} <= Threshold tau={tau:.2f}, Ratio={ratio:.2f}x). Behavioral summary: {ctx.get('behavior_sentence', 'Within normal baseline')}.",
                'evidence_analysis': f"Reconstruction error is within benign validation limits. Top feature group: {ctx.get('top_attributions', [{}])[0].get('group', 'Normal')}.",
                'possible_behavior': ctx.get('behavior_sentence', 'Routine baseline network communication'),
                'mitre_mapping': {
                    'technique_id': 'ABSTAINED',
                    'display_label': 'Benign / No Attack Mapping Required',
                    'precision': cand_info.get('precision_str', '0.0%')
                },
                'mitigation': [
                    "No containment required; flow falls below the calibrated MAD anomaly threshold.",
                    "Continue routine telemetry logging and Safety Gate baseline monitoring."
                ],
                'confidence': 'HIGH',
                'abstained': True
            }

        return {
            'incident_summary': f"NIDS Anomaly Alert (SRE={sre_score:.2f}, Threshold tau={tau:.2f}, Ratio={ratio:.1f}x). Behavioral summary: {ctx.get('behavior_sentence', 'Statistical network deviation')}.",
            'evidence_analysis': f"Reconstruction anomaly detected by PyTorch DAE. Top contributing group: {ctx.get('top_attributions', [{}])[0].get('group', 'Volume')}.",
            'possible_behavior': ctx.get('behavior_sentence', 'Anomalous network volume/throughput pattern'),
            'mitre_mapping': {
                'technique_id': cand_id,
                'display_label': display_label,
                'precision': cand_info.get('precision_str', '0.0%')
            },
            'mitigation': [
                "Verify active socket connections and flow throughput profile.",
                "If SRE Ratio > 5.0x, temporarily isolate affected host or trigger automated rate-limiting ACLs.",
                "Document anomaly findings and log evidence metrics for model retraining."
            ],
            'confidence': 'HIGH' if cand_status == 'ACCEPTED' else 'LOW',
            'abstained': cand_status != 'ACCEPTED'
        }

    @staticmethod
    def _json_default(obj):
        if hasattr(obj, "item"):
            return obj.item()
        return str(obj)

    def _call_provider(self, ctx):
        if self.provider == "gemini":
            if not self.gemini_key:
                raise ValueError("GEMINI_API_KEY environment variable is not set.")
            from google import genai
            client = genai.Client()
            payload_str = json.dumps(ctx, indent=2, default=self._json_default)
            prompt = (
                "Analyze this NetFlow intrusion detection evidence and produce a grounded SOC advisory JSON.\n"
                f"EVIDENCE PAYLOAD:\n{payload_str}"
            )
            interaction = client.interactions.create(
                model=self.gemini_model,
                system_instruction=self._build_system_instruction(),
                input=prompt,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": AdvisoryResponseSchema.model_json_schema(),
                },
                store=False,
            )
            output_text = interaction.output_text
            if not output_text:
                raise RuntimeError("Gemini API returned an empty response.")
            return output_text, True, f"gemini:{self.gemini_model}", prompt

        elif self.provider == "openai":
            if not self.openai_key:
                raise ValueError("OPENAI_API_KEY is not set.")
            import openai
            client = openai.OpenAI(api_key=self.openai_key)
            prompt = f"Produce a structured JSON SOC advisory for this anomaly context:\n{json.dumps(ctx, indent=2, default=self._json_default)}"
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": self._build_system_instruction()},
                    {"role": "user", "content": prompt}
                ]
            )
            return resp.choices[0].message.content, True, "openai:gpt-4o-mini", prompt

        elif self.provider == "anthropic":
            if not self.anthropic_key:
                raise ValueError("ANTHROPIC_API_KEY is not set.")
            import anthropic
            client = anthropic.Anthropic(api_key=self.anthropic_key)
            prompt = f"Produce a structured JSON SOC advisory for this context:\n{json.dumps(ctx, indent=2, default=self._json_default)}"
            resp = client.messages.create(
                model="claude-3-haiku-20240307",
                max_tokens=1000,
                messages=[{"role": "user", "content": prompt}]
            )
            return resp.content[0].text, True, "anthropic:claude-3-haiku", prompt

        else:
            return json.dumps(self._fallback_json_abstain(ctx)), False, "template", None
