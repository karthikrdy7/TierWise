
-- ==========================================
-- TIERWISE 2.0 DATABASE SCHEMA
-- PostgreSQL 17
-- ==========================================

-- 1. FILE METADATA
CREATE TABLE IF NOT EXISTS files (
    file_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    file_name VARCHAR(255) NOT NULL,
    object_key VARCHAR(512) NOT NULL UNIQUE,
    bucket_name VARCHAR(255) NOT NULL,

    file_type VARCHAR(50) NOT NULL,
    file_size_bytes BIGINT NOT NULL CHECK (file_size_bytes >= 0),

    current_tier VARCHAR(20) NOT NULL DEFAULT 'HOT'
        CHECK (current_tier IN ('HOT', 'COOL', 'COLD')),

    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_accessed_at TIMESTAMPTZ,

    is_active BOOLEAN NOT NULL DEFAULT TRUE
);


-- 2. FILE ACCESS HISTORY
CREATE TABLE IF NOT EXISTS access_events (
    event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    file_id UUID NOT NULL REFERENCES files(file_id)
        ON DELETE CASCADE,

    event_type VARCHAR(30) NOT NULL
        CHECK (event_type IN ('READ', 'DOWNLOAD', 'WRITE', 'DELETE')),

    accessed_at TIMESTAMPTZ NOT NULL,
    bytes_transferred BIGINT DEFAULT 0
        CHECK (bytes_transferred >= 0)
);


-- 3. STORAGE TIER DEFINITIONS
CREATE TABLE IF NOT EXISTS storage_tiers (
    tier_id SMALLINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    tier_name VARCHAR(20) NOT NULL UNIQUE
        CHECK (tier_name IN ('HOT', 'COOL', 'COLD')),

    storage_cost_per_gb_month NUMERIC(12, 6) NOT NULL,
    retrieval_cost_per_gb NUMERIC(12, 6) NOT NULL,
    transition_cost_per_object NUMERIC(12, 6) NOT NULL DEFAULT 0,

    minimum_storage_days INTEGER NOT NULL DEFAULT 0,
    retrieval_latency_description VARCHAR(100)
);


-- 4. ML PREDICTIONS
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    file_id UUID NOT NULL REFERENCES files(file_id)
        ON DELETE CASCADE,

    predicted_access_probability NUMERIC(6, 5) NOT NULL
        CHECK (
            predicted_access_probability >= 0
            AND predicted_access_probability <= 1
        ),

    prediction_horizon_days INTEGER NOT NULL,
    predicted_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    model_version VARCHAR(100) NOT NULL
);


-- 5. STORAGE RECOMMENDATIONS
CREATE TABLE IF NOT EXISTS recommendations (
    recommendation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    file_id UUID NOT NULL REFERENCES files(file_id),
    prediction_id BIGINT REFERENCES predictions(prediction_id),

    current_tier VARCHAR(20) NOT NULL,
    recommended_tier VARCHAR(20) NOT NULL,

    estimated_monthly_savings NUMERIC(12, 4),
    recommendation_reason TEXT,

    status VARCHAR(20) NOT NULL DEFAULT 'PENDING'
        CHECK (
            status IN (
                'PENDING',
                'APPROVED',
                'REJECTED',
                'COMPLETED'
            )
        ),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


-- 6. MIGRATION HISTORY
CREATE TABLE IF NOT EXISTS migration_logs (
    migration_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    file_id UUID NOT NULL REFERENCES files(file_id),

    source_tier VARCHAR(20) NOT NULL,
    destination_tier VARCHAR(20) NOT NULL,

    status VARCHAR(20) NOT NULL DEFAULT 'PENDING'
        CHECK (
            status IN (
                'PENDING',
                'IN_PROGRESS',
                'SUCCESS',
                'FAILED'
            )
        ),

    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    error_message TEXT
);


-- ==========================================
-- INDEXES FOR FASTER QUERIES
-- ==========================================

CREATE INDEX IF NOT EXISTS idx_access_file_time
ON access_events(file_id, accessed_at DESC);

CREATE INDEX IF NOT EXISTS idx_access_time
ON access_events(accessed_at);

CREATE INDEX IF NOT EXISTS idx_files_type
ON files(file_type);

CREATE INDEX IF NOT EXISTS idx_files_tier
ON files(current_tier);

CREATE INDEX IF NOT EXISTS idx_predictions_file_time
ON predictions(file_id, predicted_at DESC);

CREATE INDEX IF NOT EXISTS idx_recommendations_status
ON recommendations(status);

CREATE INDEX IF NOT EXISTS idx_migrations_file
ON migration_logs(file_id);

-- ==========================================
-- END OF SCHEMA
-- ==========================================
