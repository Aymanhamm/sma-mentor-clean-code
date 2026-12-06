"""
rag_ingest.py — Pipeline RAG avec Ollama (100% local, 100% gratuit)

Usage:
    python rag_ingest.py              # Ingère tous les PDFs dans ./docs/
    python rag_ingest.py --verify     # Test de recherche sémantique
    python rag_ingest.py --reset      # Recrée la collection Qdrant
"""

import os
import sys
import argparse
import hashlib
import json
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import pypdf

OLLAMA_URL      = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "mistral")
QDRANT_URL      = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "clean_code_docs")
DOCS_FOLDER     = Path("../docs")
CHUNK_SIZE      = 400   # mots (Ollama gère moins bien les gros chunks)
CHUNK_OVERLAP   = 40    # mots

qdrant = QdrantClient(url=QDRANT_URL)

# ── Embedding via Ollama ───────────────────────────────────────────────────────

def get_embedding(text: str) -> list[float]:
    """Génère un embedding via Ollama (modèle nomic-embed-text)."""
    # nomic-embed-text est le modèle d'embedding d'Ollama, léger et gratuit
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": "nomic-embed-text", "prompt": text},
        timeout=60
    )
    resp.raise_for_status()
    return resp.json()["embedding"]

def get_embedding_dim() -> int:
    """Détecte la dimension des embeddings du modèle."""
    test = get_embedding("test")
    return len(test)

# ── Qdrant ─────────────────────────────────────────────────────────────────────

def init_collection(reset: bool = False):
    existing = [c.name for c in qdrant.get_collections().collections]
    if reset and COLLECTION_NAME in existing:
        qdrant.delete_collection(COLLECTION_NAME)
        print(f"[RESET] Collection '{COLLECTION_NAME}' supprimée.")
        existing = []
    if COLLECTION_NAME not in existing:
        print("[INFO] Détection de la dimension des embeddings...")
        dim = get_embedding_dim()
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        print(f"[INIT] Collection '{COLLECTION_NAME}' créée (dim={dim}).")
    else:
        print(f"[OK] Collection '{COLLECTION_NAME}' existante.")

# ── PDF → chunks ───────────────────────────────────────────────────────────────

def extract_pdf(path: Path) -> list[dict]:
    pages = []
    reader = pypdf.PdfReader(str(path))
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if len(text) > 100:
            pages.append({"page": i+1, "text": text, "source": path.name})
    print(f"  → {len(pages)} pages extraites")
    return pages

def chunk_words(text: str, metadata: dict) -> list[dict]:
    words = text.split()
    chunks = []
    idx = 0
    ci  = 0
    while idx < len(words):
        chunk_words_slice = words[idx: idx + CHUNK_SIZE]
        chunk_text = " ".join(chunk_words_slice)
        uid = hashlib.md5(
            f"{metadata['source']}_p{metadata['page']}_c{ci}".encode()
        ).hexdigest()
        chunks.append({
            "id": int(uid[:8], 16),
            "text": chunk_text,
            "payload": {**metadata, "chunk_index": ci, "word_count": len(chunk_words_slice)}
        })
        idx += CHUNK_SIZE - CHUNK_OVERLAP
        ci  += 1
    return chunks

# ── Ingestion ──────────────────────────────────────────────────────────────────

def ingest():
    docs = list(DOCS_FOLDER.glob("*.pdf"))
    if not docs:
        print(f"[WARN] Aucun PDF dans '{DOCS_FOLDER.resolve()}'")
        print("  → Copier des PDFs dans le dossier docs/ et relancer.")
        return

    print(f"\n[START] {len(docs)} PDF(s) à ingérer...\n")
    total = 0

    for pdf in docs:
        print(f"📄 {pdf.name}")
        pages = extract_pdf(pdf)
        all_chunks = []
        for p in pages:
            all_chunks.extend(chunk_words(p["text"], {"source": p["source"], "page": p["page"]}))

        print(f"  → {len(all_chunks)} chunks")

        # Insérer par batch de 20
        for i in range(0, len(all_chunks), 20):
            batch = all_chunks[i:i+20]
            points = []
            for c in batch:
                vec = get_embedding(c["text"])
                points.append(PointStruct(
                    id=c["id"],
                    vector=vec,
                    payload={"text": c["text"], **c["payload"]}
                ))
            qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
            print(f"  → Batch {i//20+1} indexé ({len(points)} chunks)")

        total += len(all_chunks)
        print(f"  ✅ {pdf.name} terminé\n")

    print(f"[DONE] {total} chunks indexés au total.")

def verify():
    print("\n[VERIFY] Tests de recherche sémantique...")
    queries = [
        "single responsibility principle",
        "clean variable names",
        "code duplication DRY",
    ]
    for q in queries:
        vec = get_embedding(q)
        results = qdrant.search(
            collection_name=COLLECTION_NAME,
            query_vector=vec,
            limit=2,
            with_payload=True
        )
        print(f"\n  Query: '{q}'")
        for r in results:
            preview = r.payload.get("text", "")[:100].replace("\n", " ")
            print(f"  Score={round(r.score,3)} | {r.payload.get('source')} p.{r.payload.get('page')} | {preview}...")

    info = qdrant.get_collection(COLLECTION_NAME)
    print(f"\n[STATS] Vecteurs total : {info.vectors_count}")

if __name__ == "__main__":
    # Vérifier que nomic-embed-text est disponible
    print("=" * 55)
    print("  SMA Clean Code — Pipeline RAG (Ollama + Qdrant)")
    print("=" * 55)

    print("\n[CHECK] Vérification d'Ollama...")
    try:
        models = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()
        names  = [m["name"] for m in models.get("models", [])]
        print(f"  Modèles disponibles : {names}")
        if not any("nomic-embed-text" in n for n in names):
            print("\n  [ACTION REQUISE] Télécharger le modèle d'embedding :")
            print("  ollama pull nomic-embed-text")
            print("  (puis relancer ce script)\n")
            sys.exit(1)
    except Exception as e:
        print(f"  ❌ Ollama non accessible : {e}")
        print("  → Vérifier qu'Ollama est lancé (ollama serve)")
        sys.exit(1)

    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--reset",  action="store_true")
    args = parser.parse_args()

    init_collection(reset=args.reset)
    ingest()
    if args.verify:
        verify()
