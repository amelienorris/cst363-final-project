import sys
import numpy as np
import pandas as pd
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer
CSV = "data/ag_news_1000.csv"
DSN = "host=localhost port=5433 dbname=ag_news user=postgres password=postgres"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"

df = pd.read_csv(CSV)
df["article_text"] = df["article_text"].astype(str).str.strip()
df = df[df["article_text"].str.len() > 20].drop_duplicates("article_text").reset_index(drop=True)
model = SentenceTransformer(MODEL)
embed = model.encode(df["article_text"].tolist(), batch_size=64, normalize_embeddings=True)
rows = []
for row, embedding in zip(df.itertuples(), embed):
    vector = np.asarray(embedding, dtype=np.float32)
    record = (row.article_text, row.category, int(row.label), vector)
    rows.append(record)

query = "INSERT INTO ag_news_articles (article_text, category, label_id, embedding) VALUES (%s, %s, %s, %s)"
with psycopg.connect(DSN, autocommit=True) as connection:
    register_vector(connection)
    with connection.cursor() as cur:
        cur.executemany(query, rows)
    print(connection.execute("SELECT category, count(*) FROM ag_news_articles GROUP BY 1 ORDER BY 1").fetchall()) # confirm counts are right after embedding