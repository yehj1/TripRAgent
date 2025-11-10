-- pgvector 初始化脚本，首次使用前请在数据库中运行
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS travel_embeddings (
    id BIGSERIAL PRIMARY KEY,
    city TEXT,
    content TEXT NOT NULL,
    embedding VECTOR(512), -- 维度需与嵌入模型一致，BAAI/bge-small-zh=512
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_travel_embeddings_embedding
    ON travel_embeddings
    USING hnsw (embedding vector_cosine_ops);
