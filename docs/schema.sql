-- Empty database reference schema v1. Enable foreign_keys on every connection.
PRAGMA foreign_keys = ON;
BEGIN;
CREATE TABLE documents (
  id TEXT PRIMARY KEY NOT NULL,
  name TEXT NOT NULL,
  sha256 TEXT NOT NULL UNIQUE CHECK(length(sha256)=64),
  bytes INTEGER NOT NULL CHECK(bytes>0),
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  deleting INTEGER NOT NULL DEFAULT 0 CHECK(deleting IN (0,1))
);
CREATE TABLE builds (
  id TEXT PRIMARY KEY NOT NULL,
  document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  profile TEXT NOT NULL,
  state TEXT NOT NULL CHECK(state IN ('queued','parsing','embedding','ready','failed','retired')),
  error_code TEXT,
  warnings TEXT NOT NULL DEFAULT '[]',
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CHECK((state='failed')=(error_code IS NOT NULL))
);
CREATE UNIQUE INDEX active_build ON builds(document_id) WHERE state='ready';
CREATE UNIQUE INDEX pending_build ON builds(document_id)
  WHERE state IN ('queued','parsing','embedding');
CREATE INDEX build_history ON builds(document_id,created_at);
CREATE TABLE chunks (
  id TEXT PRIMARY KEY NOT NULL,
  build_id TEXT NOT NULL REFERENCES builds(id) ON DELETE CASCADE,
  ordinal INTEGER NOT NULL CHECK(ordinal>=0),
  location TEXT NOT NULL,
  body TEXT NOT NULL CHECK(length(body)>0),
  UNIQUE(build_id,ordinal)
);
-- P1
CREATE TABLE conversations (
  id TEXT PRIMARY KEY NOT NULL,
  title TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE turns (
  id TEXT PRIMARY KEY NOT NULL,
  conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  position INTEGER NOT NULL CHECK(position>=1),
  question TEXT NOT NULL,
  answer TEXT NOT NULL,
  model TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(conversation_id,position)
);
CREATE TABLE citations (
  turn_id TEXT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
  number INTEGER NOT NULL CHECK(number>=1),
  chunk_id TEXT REFERENCES chunks(id) ON DELETE SET NULL,
  PRIMARY KEY(turn_id,number)
);
CREATE INDEX cited_chunk ON citations(chunk_id);
PRAGMA user_version = 1;
COMMIT;
