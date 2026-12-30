import os
import json

class SecurityAdvisoryGenerator:
    """
    Stage 3.4: LLM Security Advisory Generator.
    Generates grounded SOC security advisories from NIDS empirical evidence objects.
    Defaults to template-based offline generation. Supports OpenAI and Gemini APIs
    (via the official google-genai SDK) when API keys are provided in environment variables.
    """
    DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

    def __init__(self, provider="none", model=None, strict_live=False):
        self.provider = provider.lower() if provider else "none"
        self.strict_live = strict_live
        self.gemini_model = model or os.getenv("GEMINI_MODEL", self.DEFAULT_GEMINI_MODEL)
        self.openai_key = os.getenv("OPENAI_API_KEY", None)
        self.gemini_key = os.getenv("GEMINI_API_KEY", None)

    def generate_advisory(self, alert_context):
        """
        Main entry point to generate a structured markdown advisory.
        """
        if self.provider == "openai":
            if not self.openai_key and self.strict_live:
                raise ValueError("OPENAI_API_KEY is not set.")
            if self.openai_key:
                return self._call_openai(alert_context)
        elif self.provider == "gemini":
            if not self.gemini_key and self.strict_live:
                raise ValueError("GEMINI_API_KEY is not set. Please provide your Gemini API key.")
            if self.gemini_key:
                return self._call_gemini(alert_context)

        if self.strict_live and self.provider != "none":
            raise RuntimeError(f"Live provider '{self.provider}' is not configured.")
        return self._generate_template_advisory(alert_context)

    def _generate_template_advisory(self, ctx):
        """
        Offline template-based advisory generator.
        Produces deterministic, professional markdown reports grounded strictly in empirical metrics.
        """
        sre_score = ctx.get('sre_score', 0.0)
        tau_base = ctx.get('tau_base', 2.0522)
        ratio = ctx.get('sre_ratio', sre_score / tau_base if tau_base > 0 else 0.0)
        
        behavior_sent = ctx.get('behavior_sentence', 'Statistical network behavior shift detected.')
        candidate_info = ctx.get('candidate_info', {})
        mitre_meta = ctx.get('mitre_metadata', None)
        env_indicators = ctx.get('environmental_indicators', [])
        attributions = ctx.get('top_attributions', [])
        
        # Determine Severity Level
        if ratio >= 5.0:
            severity = "CRITICAL"
            badge = "🔴 CRITICAL"
        elif ratio >= 2.0:
            severity = "HIGH"
            badge = "🟠 HIGH"
        elif ratio >= 1.0:
            severity = "MEDIUM"
            badge = "🟡 MEDIUM"
        else:
            severity = "LOW / INFORMATIONAL"
            badge = "🟢 LOW"

        # Candidate Mapping Line
        cand_status = candidate_info.get('status', 'ABSTAINED')
        display_label = candidate_info.get('display_label', 'Unclassified Anomaly')
        precision_str = candidate_info.get('precision_str', '0.0%')
        reason = candidate_info.get('reason', 'Abstained due to strict evidence criteria.')

        tech_section = ""
        if cand_status == 'ACCEPTED' and mitre_meta:
            tech_name = mitre_meta.get('name', 'Direct Network Flood')
            tech_id = mitre_meta.get('id', 'T1498')
            tactics = ", ".join(mitre_meta.get('tactics', ['Impact']))
            desc = mitre_meta.get('description', 'High-volume network flood target exhaustion.')
            mitigations = mitre_meta.get('mitigations', [])

            mit_items = ""
            if mitigations:
                for m in mitigations[:3]:
                    mit_items += f"  - **{m.get('id', 'M1037')} ({m.get('name', 'Filter Target Traffic')})**: {m.get('description', 'Implement traffic filtering rules.')[:150]}\n"
            else:
                mit_items = "  - Apply upstream rate-limiting and ACL filtering for high-volume protocol floods.\n  - Deploy BGP Anycast scrubbing or cloud DDoS protection for sustained volume anomalies.\n"

            tech_section = f"""### 3. MITRE ATT&CK Threat Mapping
- **Candidate Technique**: `{tech_id}` — **{tech_name}**
- **Tactics**: `{tactics}`
- **Evidence Precision**: `{precision_str}` (Test-Split Rule Precision)
- **Technique Description**: {desc[:250]}...

#### Recommended MITRE Mitigations:
{mit_items}"""
        else:
            tech_section = f"""### 3. Threat Classification & Abstention Context
- **Verdict**: **UNCLASSIFIED ANOMALY**
- **Reason for Abstention**: {reason}
- **Precision Assessment**: Rule precision `{precision_str}` is below the required 50% confidence threshold.
- **SOC Guidance**: The system strictly abstains from assigning specific MITRE attack labels to prevent false technique hallucination. Treat as a generic statistical volume/rate anomaly."""

        # Environmental Indicators Section
        env_section = ""
        if env_indicators:
            env_items = "".join([f"  - `{ind['name']}`: share = {ind['share']*100:.1f}%\n" for ind in env_indicators[:2]])
            env_section = f"\n> [!NOTE] **Environmental / Testbed-Sensitive Indicators**\n{env_items}"

        # Top Attributions List
        attr_items = ""
        if attributions:
            for a in attributions[:4]:
                attr_items += f"  - `{a.get('group', 'Volume')}` (z={a.get('z_score', 0.0):+.2f}): {a.get('description', 'Feature contribution')}\n"

        advisory_md = f"""## 🛡️ Security Advisory Report — Alert #{ctx.get('flow_id', 'FLOW-001')}

### 1. Executive Summary
- **Severity**: {badge}
- **Standardized Reconstruction Error (SRE)**: `{sre_score:.4f}` (Threshold $\\tau = {tau_base:.4f}$, Ratio = `{ratio:.2f}\\times \\tau$)
- **Behavioral Summary**: *"{behavior_sent}"*
- **Candidate Classification**: **{display_label}**

{env_section}

### 2. Empirical Feature Attribution & Behavior Analysis
The Denoising Autoencoder (DAE) detected a statistically significant reconstruction anomaly. The primary contributing feature groups and signed deviations ($z$-scores) relative to the benign median are:
{attr_items}

{tech_section}

### 4. SOC Recommended Action Plan
1. **Immediate Containment (0–15 Minutes)**:
   - Verify active socket connections and flow throughput associated with the flagged protocol/port profile.
   - If SRE Ratio $> 5.0\\times$, temporarily isolate affected host or trigger automated rate-limiting ACLs.
2. **Investigation & Validation (15–60 Minutes)**:
   - Inspect packet sizes and TCP flags to confirm whether traffic represents legitimate load growth or malicious activity.
   - Review Safety Gate drift status: if Needs Review alerts are active, audit recent network topology changes.
3. **Remediation & Logging**:
   - Document anomaly findings and log evidence metrics for model retraining and safety gate review.
"""
        return advisory_md.strip()

    def _call_openai(self, ctx):
        try:
            import openai
            client = openai.OpenAI(api_key=self.openai_key)
            prompt = f"Generate a SOC Security Advisory markdown report for this anomaly context:\n{json.dumps(ctx, indent=2)}"
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are an expert Cybersecurity Incident Response Analyst."},
                    {"role": "user", "content": prompt}
                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"OpenAI API Call Failed ({e}). Falling back to Template Advisory:\n\n" + self._generate_template_advisory(ctx)

    def _call_gemini(self, ctx):
        try:
            from google import genai
            client = genai.Client(api_key=self.gemini_key)
            payload_str = json.dumps(ctx, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
            system_instruction = (
                "You are a Tier-3 SOC Security Analyst. Produce a grounded Markdown SOC Security Advisory "
                "report strictly using the provided SRE, DAE attribution, TCP flag, and MITRE verification data. "
                "Never invent unsupported technique IDs; if candidate_info.status is ABSTAINED or is_anomaly is false, "
                "explicitly state abstention/benign status."
            )
            prompt = f"Generate a SOC Security Advisory markdown report for this telemetry context:\n{payload_str}"
            interaction = client.interactions.create(
                model=self.gemini_model,
                system_instruction=system_instruction,
                input=prompt,
                store=False,
            )
            if not interaction.output_text:
                raise RuntimeError("Gemini API returned empty text.")
            return interaction.output_text
        except Exception as e:
            if self.strict_live:
                raise
            return f"Gemini API Call Failed ({e}). Falling back to Template Advisory:\n\n" + self._generate_template_advisory(ctx)
