import os
import json
import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

class ChromaMITRERAGStore:
    """
    Phase 6: Real ChromaDB Vector Store & Hybrid RAG Engine for MITRE ATT&CK Enterprise Techniques.
    Uses SentenceTransformer ('all-MiniLM-L6-v2') embeddings stored in a real ChromaDB collection.
    Features:
    - Metadata filtering by tactic and context tags
    - Direct lookup by Technique ID for exact rule-proposed validation
    - Dense similarity search for "related techniques" list
    """
    def __init__(self, json_path=None, persist_dir=None):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = os.path.abspath(os.path.join(script_dir, "..", ".."))

        if json_path is None:
            json_path = os.path.join(project_dir, "data", "mitre_attack_parsed.json")
        if persist_dir is None:
            persist_dir = os.path.join(project_dir, "data", "chroma_db_store")

        self.json_path = json_path
        self.persist_dir = persist_dir
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        
        self.chroma_client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.chroma_client.get_or_create_collection(name="mitre_attack_enterprise")

        self.techniques_dict = {}
        if os.path.exists(self.json_path):
            self._initialize_chroma_collection()

    def _initialize_chroma_collection(self):
        with open(self.json_path, 'r', encoding='utf-8') as f:
            techs = json.load(f)

        self.techniques_dict = {t['id']: t for t in techs}

        # Check if collection is already populated
        if self.collection.count() > 0:
            return

        documents = []
        metadatas = []
        ids = []

        for t in techs:
            t_id = t['id']
            t_name = t['name']
            tactics_str = ", ".join(t.get('tactics', []))
            desc_short = t.get('description', '')[:300]
            
            doc_text = f"Technique ID: {t_id}. Name: {t_name}. Tactics: {tactics_str}. Description: {desc_short}"
            documents.append(doc_text)
            metadatas.append({
                'id': t_id,
                'name': t_name,
                'tactic': t.get('tactics', ['Impact'])[0] if t.get('tactics') else 'Impact'
            })
            ids.append(t_id)

        embeddings = self.encoder.encode(documents, show_progress_bar=False).tolist()
        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )

    def query_semantic(self, query_text, allowed_tactics=None, top_k=5):
        q_emb = self.encoder.encode([query_text], show_progress_bar=False).tolist()
        
        where_clause = None
        if allowed_tactics and len(allowed_tactics) == 1:
            where_clause = {"tactic": allowed_tactics[0]}

        results = self.collection.query(
            query_embeddings=q_emb,
            n_results=top_k * 2,
            where=where_clause
        )

        res_list = []
        if results and results['ids'] and len(results['ids'][0]) > 0:
            for idx in range(len(results['ids'][0])):
                t_id = results['ids'][0][idx]
                dist = results['distances'][0][idx] if 'distances' in results and results['distances'] else 0.5
                # Convert distance to cosine similarity (1.0 - dist/2)
                sim = max(0.0, 1.0 - (dist / 2.0))
                
                tech = self.techniques_dict.get(t_id, {})
                res_list.append({
                    'id': t_id,
                    'name': tech.get('name', 'Direct Network Flood'),
                    'tactics': tech.get('tactics', ['Impact']),
                    'similarity': float(sim),
                    'description': tech.get('description', '')[:200]
                })

        res_list = sorted(res_list, key=lambda x: x['similarity'], reverse=True)
        return res_list[:top_k]

    def get_technique_by_id(self, tech_id):
        """
        Direct exact technique metadata lookup by Technique ID.
        """
        if not tech_id:
            return None

        # Clean ID (e.g., T1498.001 -> T1498)
        base_id = tech_id.split('.')[0]
        
        for t_id, t_info in self.techniques_dict.items():
            if t_id == tech_id or t_id == base_id or t_id.startswith(base_id):
                return {
                    'id': t_info['id'],
                    'name': t_info['name'],
                    'tactics': t_info.get('tactics', ['Impact']),
                    'description': t_info.get('description', ''),
                    'mitigations': t_info.get('mitigations', [])
                }
        return None
