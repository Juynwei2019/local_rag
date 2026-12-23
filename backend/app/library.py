import hashlib
import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import chromadb
from chromadb.config import Settings

from .embedding import chunks


class Library:
    def __init__(self, root, encoder):
        self.root, self.encoder = root, encoder
        self.files = root / "uploads"
        self.files.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                schema = Path(__file__).resolve().parents[2] / "docs/schema.sql"
                db.executescript(schema.read_text(encoding="utf8"))
        self.client = chromadb.PersistentClient(
            path=str(root / "chroma"), settings=Settings(anonymized_telemetry=False)
        )
        self.worker = ThreadPoolExecutor(max_workers=1)
        if encoder:
            self.index = self.client.get_or_create_collection(
                encoder.profile,
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )
            self.recover()

    def close(self):
        self.worker.shutdown()
        self.client.close()

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.root / "library.sqlite")
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def recover(self):
        with self.db() as db:
            rows = db.execute(
                """SELECT b.*,d.name FROM builds b JOIN documents d ON b.document_id=d.id
            WHERE b.profile=? AND b.state NOT IN ('failed','retired')""",
                (self.encoder.profile,),
            ).fetchall()
        for row in rows:
            bid = row["id"]
            if row["state"] == "ready":
                with self.db() as db:
                    ids = {
                        r[0]
                        for r in db.execute(
                            "SELECT id FROM chunks WHERE build_id=?", (bid,)
                        )
                    }
                if ids and ids == set(
                    self.index.get(where={"build_id": bid}, include=[])["ids"]
                ):
                    continue
            self.update(bid, "queued")
            self.worker.submit(self.build, bid, row["document_id"], row["name"])

    def submit(self, name, data):
        digest = hashlib.sha256(data).hexdigest()
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT id FROM documents WHERE sha256=?", (digest,)
            ).fetchone()
            if row:
                did = row[0]
                if db.execute(
                    "SELECT 1 FROM builds WHERE document_id=? AND profile=? AND state NOT IN ('failed','retired')",
                    (did, self.encoder.profile),
                ).fetchone():
                    return did, False
                db.execute("UPDATE documents SET name=? WHERE id=?", (name, did))
                db.execute(
                    "UPDATE builds SET state='retired' WHERE document_id=? AND state NOT IN ('failed','retired')",
                    (did,),
                )
            else:
                did = str(uuid4())
                db.execute(
                    "INSERT INTO documents(id,name,sha256,bytes) VALUES(?,?,?,?)",
                    (did, name, digest, len(data)),
                )
            temp = self.files / (did + ".tmp")
            temp.write_bytes(data)
            temp.replace(self.files / did)
            bid = str(uuid4())
            db.execute(
                "INSERT INTO builds(id,document_id,profile,state) VALUES(?,?,?,'queued')",
                (bid, did, self.encoder.profile),
            )
        self.worker.submit(self.build, bid, did, name)
        return did, True

    def update(self, bid, state, code=None, warnings=()):
        with self.db() as db:
            db.execute(
                "UPDATE builds SET state=?,error_code=?,warnings=? WHERE id=?",
                (state, code, json.dumps(warnings), bid),
            )

    def build(self, bid, did, name):
        code = "PARSE_FAILED"
        warnings = []
        try:
            self.update(bid, "parsing")
            self.index.delete(where={"build_id": bid})
            with self.db() as db:
                db.execute("DELETE FROM chunks WHERE build_id=?", (bid,))
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("parse.py")),
                    str(self.files / did),
                    Path(name).suffix.lower(),
                ],
                capture_output=True,
                check=True,
                timeout=60,
            )
            blocks, warnings = json.loads(proc.stdout)
            if not blocks:
                self.update(bid, "failed", "NO_TEXT", warnings)
                return
            code = "EMBED_FAILED"
            self.update(bid, "embedding", warnings=warnings)
            rows = [
                (str(uuid4()), bid, i, json.dumps(loc), body)
                for i, (loc, body) in enumerate(
                    chunks(blocks, self.encoder.token_count)
                )
            ]
            with self.db() as db:
                db.executemany("INSERT INTO chunks VALUES(?,?,?,?,?)", rows)
            for i in range(0, len(rows), 16):
                batch = rows[i : i + 16]
                self.index.upsert(
                    ids=[r[0] for r in batch],
                    embeddings=self.encoder.encode([r[4] for r in batch]),
                    metadatas=[{"build_id": bid, "document_id": did} for _ in batch],
                )
            if set(self.index.get(where={"build_id": bid}, include=[])["ids"]) != {
                r[0] for r in rows
            }:
                raise RuntimeError("Incomplete index")
            self.update(bid, "ready", warnings=warnings)
        except Exception:  # noqa: BLE001 - isolate parser, ONNX and database failures per job
            self.update(bid, "failed", code, warnings)
            self.index.delete(where={"build_id": bid})

    def documents(self, did=None, limit=20, offset=0):
        with self.db() as db:
            total = db.execute("SELECT count(*) FROM documents").fetchone()[0]
            rows = db.execute(
                """SELECT d.*, b.id AS bid,b.state,b.profile,b.error_code,b.warnings
              FROM documents d JOIN builds b ON b.rowid=(SELECT max(rowid) FROM builds WHERE document_id=d.id)
              WHERE (? IS NULL OR d.id=?) ORDER BY d.created_at DESC,d.id DESC LIMIT ? OFFSET ?""",
                (did, did, limit, offset),
            ).fetchall()
        items = []
        for row in rows:
            warnings = json.loads(row["warnings"])
            active = row["state"] == "ready"
            if self.encoder and self.encoder.profile != row["profile"]:
                warnings.append("REUPLOAD_REQUIRED")
                active = False
            items.append(
                {
                    "id": row["id"],
                    "name": row["name"],
                    "bytes": row["bytes"],
                    "created_at": row["created_at"].replace(" ", "T") + "Z",
                    "deleting": False,
                    "active_build_id": row["bid"] if active else None,
                    "latest_build": {
                        "id": row["bid"],
                        "state": row["state"],
                        "error_code": row["error_code"],
                        "warnings": warnings,
                    },
                }
            )
        return {"items": items, "total": total}

    def search(self, query, k):
        with self.db() as db:
            builds = [
                r[0]
                for r in db.execute(
                    """SELECT b.id FROM builds b JOIN documents d ON b.document_id=d.id
                         WHERE b.state='ready' AND b.profile=? AND d.deleting=0""",
                    (self.encoder.profile,),
                )
            ]
            if not builds:
                return []
            vector = self.encoder.encode(
                ["为这个句子生成表示以用于检索相关文章：" + query]
            )
            result = self.index.query(
                query_embeddings=vector,
                where={"build_id": {"$in": builds}},
                n_results=k * 3,
                include=["distances"],
            )
            items, seen = [], set()
            for cid, distance in zip(
                result["ids"][0], result["distances"][0], strict=True
            ):
                row = db.execute(
                    """SELECT c.*,d.id AS did,d.name FROM chunks c JOIN builds b ON c.build_id=b.id
                     JOIN documents d ON b.document_id=d.id WHERE c.id=? AND b.state='ready'""",
                    (cid,),
                ).fetchone()
                if row and row["body"] not in seen:
                    seen.add(row["body"])
                    items.append(
                        {
                            "number": len(items) + 1,
                            "chunk_id": cid,
                            "document_id": row["did"],
                            "name": row["name"],
                            "location": json.loads(row["location"]),
                            "text": row["body"],
                            "score": 1 - distance,
                        }
                    )
                    if len(items) == k:
                        break
            return items
