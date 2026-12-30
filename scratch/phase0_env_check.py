import sys
import os
import torch

print(f"Python Version: {sys.version}")
print(f"PyTorch Version: {torch.__version__}")
print(f"CPU Core Count: {os.cpu_count()}")

try:
    import chromadb
    print(f"ChromaDB Version: {chromadb.__version__}")
except ImportError as e:
    print(f"ChromaDB Import Error: {e}")

try:
    from sentence_transformers import SentenceTransformer
    print("SentenceTransformers: Available")
except ImportError as e:
    print(f"SentenceTransformers Import Error: {e}")

data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
print("\nChecking Dataset Files in:", data_dir)
if os.path.exists(data_dir):
    for root, dirs, files in os.walk(data_dir):
        for f in files:
            p = os.path.join(root, f)
            sz_mb = os.path.getsize(p) / (1024 * 1024)
            print(f"  - {f} ({sz_mb:.2f} MB)")
else:
    print("Data directory missing!")
