import os
import hashlib
from uuid import uuid4
from datetime import datetime, timezone

import psycopg


def save_predictions(results, model_path):
    batch_id = uuid4()

    version = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()[:12]

    scored_at = datetime.now(timezone.utc)

    with psycopg.connect(
        host=os.environ["DB_HOST"],
        port=5432,
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=10,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    batch_id UUID NOT NULL,
                    mql_id TEXT NOT NULL,
                    probability_closed DOUBLE PRECISION
                        NOT NULL CHECK (
                            probability_closed BETWEEN 0 AND 1
                        ),
                    origin TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    scored_at TIMESTAMPTZ NOT NULL,
                    PRIMARY KEY (batch_id, mql_id)
                )
            """)

            rows = [
                (
                    batch_id,
                    str(row.mql_id),
                    float(row.probability_closed),
                    str(row.origin),
                    version,
                    scored_at,
                )
                for row in results.itertuples(index=False)
            ]

            cur.executemany("""
                INSERT INTO predictions (
                    batch_id, mql_id, probability_closed,
                    origin, model_version, scored_at
                )
                VALUES (%s, %s, %s, %s, %s, %s)
            """, rows)

    print(f"Saved {len(rows)} predictions to PostgreSQL")
    print(f"Batch ID: {batch_id}")
