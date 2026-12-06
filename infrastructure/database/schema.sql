-- ARAV Canonical PostgreSQL / SQLite-compatible Metadata Schema
-- Synchronized with core/storage/database.py ORM definitions.

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    original_filename VARCHAR(255) NOT NULL,
    file_format VARCHAR(32) NOT NULL,
    file_size_bytes BIGINT NOT NULL,
    sha256 VARCHAR(128) NOT NULL,
    fingerprint_engine VARCHAR(64) DEFAULT 'python_hashlib',
    parquet_path TEXT NOT NULL,
    row_count BIGINT NOT NULL,
    column_count INTEGER NOT NULL,
    description TEXT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_datasets_sha256 ON datasets (sha256);

CREATE TABLE IF NOT EXISTS research_artifacts (
    artifact_id VARCHAR(64) PRIMARY KEY,
    artifact_type VARCHAR(64) NOT NULL,
    dataset_id VARCHAR(64),
    investigation_id VARCHAR(64),
    status VARCHAR(64),
    payload_json TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_artifacts_type ON research_artifacts (artifact_type);
CREATE INDEX IF NOT EXISTS idx_artifacts_dataset ON research_artifacts (dataset_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_investigation ON research_artifacts (investigation_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_status ON research_artifacts (status);

CREATE TABLE IF NOT EXISTS audit_logs (
    id SERIAL PRIMARY KEY,
    event_type VARCHAR(64) NOT NULL,
    actor VARCHAR(128) NOT NULL,
    entity_id VARCHAR(64),
    detail_json TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_audit_event_type ON audit_logs (event_type);
CREATE INDEX IF NOT EXISTS idx_audit_entity_id ON audit_logs (entity_id);
