"""SQL migrations. `v1` is the base schema; `web-v1` adds browser upload sessions.

Schema changes are new migrations; never edit a shipped one.
"""

V1 = """
CREATE TABLE jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL,
  source_kind TEXT NOT NULL CHECK (source_kind IN ('upload','url')),
  source_url TEXT,
  source_filename TEXT,
  import_path TEXT,
  import_move INTEGER NOT NULL DEFAULT 0 CHECK (import_move IN (0,1)),
  source_size_bytes INTEGER,
  duration_seconds REAL,
  stage TEXT NOT NULL DEFAULT 'queued' CHECK (stage IN ('queued','ingest','extract','transcribe','diarize','merge','summarize','persist','done','failed')),
  whisper_model TEXT NOT NULL DEFAULT 'medium' CHECK (whisper_model IN ('tiny','base','small','medium','large-v3')),
  summarize_model TEXT NOT NULL DEFAULT 'qwen3-8b-4bit',
  summarize_prompt_version TEXT NOT NULL DEFAULT 'summarize_v1',
  claimed_at TEXT,
  claimed_by TEXT,
  note_id INTEGER REFERENCES notes(id) ON DELETE SET NULL,
  note_path TEXT,
  approved_at TEXT,
  audio_discarded_at TEXT,
  error_message TEXT,
  error_stage TEXT,
  retry_count INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  completed_at TEXT
);
CREATE INDEX idx_jobs_queue ON jobs (stage, created_at) WHERE stage NOT IN ('done','failed');
CREATE INDEX idx_jobs_status ON jobs (stage, completed_at DESC);
CREATE INDEX idx_jobs_created ON jobs (created_at DESC);
CREATE INDEX idx_jobs_note_id ON jobs (note_id);
CREATE TRIGGER tr_jobs_updated_at AFTER UPDATE ON jobs FOR EACH ROW WHEN NEW.updated_at = OLD.updated_at
BEGIN UPDATE jobs SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id = NEW.id; END;

CREATE TABLE job_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
  stage TEXT NOT NULL,
  event_type TEXT NOT NULL CHECK (event_type IN ('start','progress','complete','error')),
  progress_pct REAL,
  message TEXT,
  details TEXT CHECK (details IS NULL OR json_valid(details)),
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX idx_job_events_job ON job_events (job_id, id);

CREATE TABLE transcription_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
  whisper_model TEXT NOT NULL,
  language TEXT,
  duration_seconds REAL,
  segments TEXT NOT NULL CHECK (json_valid(segments)),
  speaker_segments TEXT CHECK (speaker_segments IS NULL OR json_valid(speaker_segments)),
  speaker_count INTEGER,
  aligned_segments TEXT CHECK (aligned_segments IS NULL OR json_valid(aligned_segments)),
  transcribed_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  diarized_at TEXT,
  UNIQUE (job_id, whisper_model)
);
CREATE INDEX idx_transcription_job ON transcription_runs (job_id, transcribed_at DESC);

CREATE TABLE notes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  note_uuid TEXT NOT NULL UNIQUE,
  job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
  transcription_run_id INTEGER NOT NULL REFERENCES transcription_runs(id),
  template_version TEXT NOT NULL,
  prompt_version TEXT NOT NULL,
  summarize_model TEXT NOT NULL,
  title TEXT NOT NULL,
  body_md TEXT NOT NULL,
  tldr TEXT,
  key_points TEXT CHECK (key_points IS NULL OR json_valid(key_points)),
  action_items TEXT CHECK (action_items IS NULL OR json_valid(action_items)),
  speakers TEXT CHECK (speakers IS NULL OR json_valid(speakers)),
  file_path TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE UNIQUE INDEX idx_notes_job ON notes (job_id);
CREATE INDEX idx_notes_transcription_run ON notes (transcription_run_id);
CREATE INDEX idx_notes_created ON notes (created_at DESC);

CREATE VIRTUAL TABLE notes_fts USING fts5(title, tldr, body_md, content='notes', content_rowid='id', tokenize='porter unicode61');
CREATE TRIGGER notes_ai AFTER INSERT ON notes BEGIN
  INSERT INTO notes_fts(rowid, title, tldr, body_md) VALUES (new.id, new.title, new.tldr, new.body_md);
END;
CREATE TRIGGER notes_ad AFTER DELETE ON notes BEGIN
  INSERT INTO notes_fts(notes_fts, rowid, title, tldr, body_md) VALUES ('delete', old.id, old.title, old.tldr, old.body_md);
END;
CREATE TRIGGER notes_au AFTER UPDATE ON notes BEGIN
  INSERT INTO notes_fts(notes_fts, rowid, title, tldr, body_md) VALUES ('delete', old.id, old.title, old.tldr, old.body_md);
  INSERT INTO notes_fts(rowid, title, tldr, body_md) VALUES (new.id, new.title, new.tldr, new.body_md);
END;

CREATE VIRTUAL TABLE transcript_fts USING fts5(job_id UNINDEXED, segment_index UNINDEXED, start_seconds UNINDEXED, speaker_id UNINDEXED, text, tokenize='porter unicode61');
CREATE TRIGGER tr_jobs_ad_transcript AFTER DELETE ON jobs BEGIN
  DELETE FROM transcript_fts WHERE job_id = OLD.id;
END;

CREATE TABLE llm_calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  purpose TEXT NOT NULL,
  job_id INTEGER REFERENCES jobs(id) ON DELETE SET NULL,
  model TEXT NOT NULL,
  prompt_tokens INTEGER,
  completion_tokens INTEGER,
  latency_ms INTEGER,
  success INTEGER NOT NULL CHECK (success IN (0,1)),
  error TEXT,
  request TEXT CHECK (request IS NULL OR json_valid(request)),
  response TEXT CHECK (response IS NULL OR json_valid(response)),
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX idx_llm_calls_recent ON llm_calls (created_at DESC);
CREATE INDEX idx_llm_calls_job ON llm_calls (job_id);

CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);

"""

WEB_V1 = """
CREATE TABLE upload_sessions (
  id TEXT PRIMARY KEY,
  filename TEXT NOT NULL,
  total_size INTEGER NOT NULL CHECK (total_size > 0),
  received_bytes INTEGER NOT NULL DEFAULT 0,
  storage_path TEXT NOT NULL,
  title TEXT,
  whisper_model TEXT NOT NULL DEFAULT 'medium',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  completed_at TEXT,
  job_id INTEGER REFERENCES jobs(id) ON DELETE SET NULL
);
CREATE INDEX idx_upload_sessions_expiry ON upload_sessions (updated_at) WHERE completed_at IS NULL;
"""

MIGRATIONS = [("v1", V1), ("web-v1", WEB_V1)]
