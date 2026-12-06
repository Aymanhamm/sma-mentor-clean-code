"""
mcp_server.py — Serveur MCP local (100% gratuit, pas de Google)

Outils exposés aux agents n8n :
  POST /tools/search_knowledge_base  → RAG dans Qdrant
  POST /tools/save_review_to_db      → SQLite
  POST /tools/get_student_history    → Historique SQLite
  GET  /tools/export_csv             → Export CSV de toutes les reviews
  GET  /health
  GET  /tools

Usage: python mcp_server.py
"""

import os
import sqlite3
import json
import csv
import requests
from datetime import datetime
from pathlib import Path
from io import StringIO

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()

OLLAMA_URL      = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
QDRANT_URL      = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "clean_code_docs")
DB_PATH         = os.getenv("DB_PATH", "data/reviews.db")
MCP_HOST        = os.getenv("MCP_HOST", "0.0.0.0")
MCP_PORT        = int(os.getenv("MCP_PORT", "8000"))

qdrant = QdrantClient(url=QDRANT_URL)

# ── SQLite init ────────────────────────────────────────────────────────────────

def init_db():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at      TEXT NOT NULL,
            student_name    TEXT,
            student_email   TEXT,
            language        TEXT,
            code_hash       TEXT,
            smells          TEXT,
            score           INTEGER,
            review_text     TEXT,
            refactored_code TEXT,
            status          TEXT DEFAULT 'completed'
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ── Helpers ────────────────────────────────────────────────────────────────────

def get_embedding(text: str) -> list[float]:
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": "nomic-embed-text", "prompt": text},
        timeout=30
    )
    resp.raise_for_status()
    return resp.json()["embedding"]

# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(title="MCP Server — SMA Clean Code (local)", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Schémas ────────────────────────────────────────────────────────────────────

class SearchReq(BaseModel):
    query: str
    top_k: int = 4

class ReviewData(BaseModel):
    student_name:    str
    student_email:   str
    language:        str
    code_hash:       str
    smells:          list[str]
    score:           int
    review_text:     str
    refactored_code: str = ""

class StudentQuery(BaseModel):
    email: str

# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.get("/tools")
def list_tools():
    return {"tools": [
        {"name": "search_knowledge_base", "endpoint": "/tools/search_knowledge_base", "method": "POST"},
        {"name": "save_review_to_db",     "endpoint": "/tools/save_review_to_db",     "method": "POST"},
        {"name": "get_student_history",   "endpoint": "/tools/get_student_history",   "method": "POST"},
        {"name": "export_csv",            "endpoint": "/tools/export_csv",            "method": "GET"},
    ]}


@app.post("/tools/search_knowledge_base")
def search_knowledge_base(req: SearchReq):
    """RAG : recherche sémantique dans Qdrant via Ollama embeddings."""
    try:
        vec = get_embedding(req.query)
        results = qdrant.search(
            collection_name=COLLECTION_NAME,
            query_vector=vec,
            limit=req.top_k,
            with_payload=True
        )
        return {
            "success": True,
            "query": req.query,
            "results": [
                {
                    "score":  round(r.score, 4),
                    "text":   r.payload.get("text", ""),
                    "source": r.payload.get("source", ""),
                    "page":   r.payload.get("page", 0),
                }
                for r in results
            ]
        }
    except Exception as e:
        # Fallback gracieux si Qdrant/Ollama ne répond pas
        return {
            "success": False,
            "error": str(e),
            "results": [],
            "fallback_message": "Use general Clean Code principles (SRP, DRY, KISS, meaningful names)."
        }


@app.post("/tools/save_review_to_db")
def save_review(data: ReviewData):
    """Sauvegarde une review en SQLite."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""
            INSERT INTO reviews
              (created_at, student_name, student_email, language, code_hash,
               smells, score, review_text, refactored_code, status)
            VALUES (?,?,?,?,?,?,?,?,?,?)
        """, (
            datetime.now().isoformat(),
            data.student_name, data.student_email, data.language,
            data.code_hash, json.dumps(data.smells), data.score,
            data.review_text, data.refactored_code, "completed"
        ))
        conn.commit()
        last_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.close()
        return {"success": True, "review_id": last_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tools/get_student_history")
def get_history(q: StudentQuery):
    """Historique des reviews d'un étudiant."""
    try:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute("""
            SELECT created_at, language, score, smells
            FROM reviews WHERE student_email=?
            ORDER BY created_at DESC LIMIT 10
        """, (q.email,)).fetchall()
        conn.close()
        history = [{"date": r[0][:10], "language": r[1], "score": r[2],
                    "smells_count": len(json.loads(r[3] or "[]"))} for r in rows]
        avg = round(sum(h["score"] for h in history) / len(history), 1) if history else None
        return {"success": True, "email": q.email, "total": len(history),
                "average_score": avg, "history": history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tools/export_csv")
def export_csv():
    """Exporte toutes les reviews en CSV téléchargeable."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT * FROM reviews ORDER BY created_at DESC").fetchall()
    cols = [d[1] for d in conn.execute("PRAGMA table_info(reviews)").fetchall()]
    conn.close()

    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(cols)
    writer.writerows(rows)
    output.seek(0)

    filename = f"reviews_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  MCP Server — SMA Clean Code (local, gratuit)")
    print(f"  http://localhost:{MCP_PORT}")
    print(f"  Export CSV : http://localhost:{MCP_PORT}/tools/export_csv")
    print("=" * 55)
    uvicorn.run(app, host=MCP_HOST, port=MCP_PORT)
