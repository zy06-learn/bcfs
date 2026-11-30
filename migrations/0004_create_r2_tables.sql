-- Round 2 human evaluation: name-based entry, automatic batch assignment.
CREATE TABLE IF NOT EXISTS r2_batches (
  batch_id INTEGER PRIMARY KEY,
  holder_key TEXT,
  claimed_at TEXT,
  last_active TEXT,
  completed_at TEXT
);

CREATE TABLE IF NOT EXISTS r2_annotators (
  name_key TEXT PRIMARY KEY,
  display_name TEXT NOT NULL,
  annotator_code TEXT,
  batch_id INTEGER,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS r2_responses (
  name_key TEXT NOT NULL,
  batch_id INTEGER NOT NULL,
  eval_id TEXT NOT NULL,
  preference TEXT NOT NULL,
  A_consistency INTEGER NOT NULL,
  A_relevance INTEGER NOT NULL,
  A_coherence INTEGER NOT NULL,
  A_clarity INTEGER NOT NULL,
  A_conciseness INTEGER NOT NULL,
  B_consistency INTEGER NOT NULL,
  B_relevance INTEGER NOT NULL,
  B_coherence INTEGER NOT NULL,
  B_clarity INTEGER NOT NULL,
  B_conciseness INTEGER NOT NULL,
  comment TEXT NOT NULL DEFAULT '',
  saved_at TEXT NOT NULL,
  PRIMARY KEY (name_key, eval_id)
);

CREATE INDEX IF NOT EXISTS idx_r2_responses_eval_id ON r2_responses (eval_id);
