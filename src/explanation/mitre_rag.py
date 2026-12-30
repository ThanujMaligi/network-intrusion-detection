import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer

class NumpyCosineStore:
    """
    Stage 3.3: NumPy Cosine Store for MITRE ATT&CK Vector RAG.
    Vectorized dense cosine similarity retrieval using SentenceTransformer ('all-MiniLM-L6-v2').
    """
    def __init__(self, json_path=None):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.techniques = []
        self.embeddings = None
        
        if json_path and os.path.exists(json_path):
            self.load_mitre_json(json_path)

    def load_mitre_json(self, json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            self.techniques = json.load(f)

        texts = []
        for tech in self.techniques:
            tactics_str = ", ".join(tech.get('tactics', []))
            text = f"Technique ID: {tech['id']}. Name: {tech['name']}. Tactics: {tactics_str}. Description: {tech['description'][:300]}"
            texts.append(text)

        # Compute normalized embeddings
        raw_embs = self.model.encode(texts, batch_size=64, show_progress_bar=False)
        norms = np.linalg.norm(raw_embs, axis=1, keepdims=True) + 1e-12
        self.embeddings = raw_embs / norms

    def query(self, query_text, allowed_tactics=None, top_k=5):
        if self.embeddings is None or len(self.techniques) == 0:
            raise ValueError("NumpyCosineStore is empty. Call load_mitre_json first.")

        q_emb = self.model.encode([query_text], show_progress_bar=False)[0]
        q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-12)

        sims = np.dot(self.embeddings, q_norm)

        results = []
        for idx, sim in enumerate(sims):
            tech = self.techniques[idx]
            if allowed_tactics:
                tech_tactics = [t.lower() for t in tech.get('tactics', [])]
                allowed_lower = [a.lower() for a in allowed_tactics]
                if not any(t in allowed_lower for t in tech_tactics):
                    continue
            results.append({
                'id': tech['id'],
                'name': tech['name'],
                'tactics': tech.get('tactics', []),
                'similarity': float(sim),
                'description': tech['description'][:200]
            })

        results = sorted(results, key=lambda x: x['similarity'], reverse=True)
        return results[:top_k]

    def get_technique_by_id(self, tech_id):
        """
        Fetches full MITRE ATT&CK technique metadata (name, tactics, description, mitigations)
        directly by technique ID.
        """
        for tech in self.techniques:
            if tech['id'] == tech_id or tech['id'].startswith(tech_id):
                return {
                    'id': tech['id'],
                    'name': tech['name'],
                    'tactics': tech.get('tactics', []),
                    'description': tech.get('description', ''),
                    'mitigations': tech.get('mitigations', [])
                }
        return None

