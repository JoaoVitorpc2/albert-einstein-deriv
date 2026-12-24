"""Compare public-schema row counts between Neon and local PostgreSQL."""
from __future__ import annotations
import os
import sys
import psycopg
from psycopg import sql

def table_counts(connection: psycopg.Connection) -> dict[str, int]:
    tables = connection.execute(
        "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
    ).fetchall()
    result: dict[str, int] = {}
    for (table_name,) in tables:
        query = sql.SQL("SELECT COUNT(*) FROM {}.{}").format(
            sql.Identifier("public"), sql.Identifier(table_name)
        )
        result[table_name] = int(connection.execute(query).fetchone()[0])
    return result

def main() -> None:
    source_url = os.getenv("NEON_SOURCE_URL", "").strip()
    target_url = os.getenv("DATABASE_URL", "").strip()
    if not source_url or not target_url:
        raise SystemExit("NEON_SOURCE_URL e DATABASE_URL são obrigatórias.")
    with psycopg.connect(source_url, connect_timeout=20) as source:
        source_counts = table_counts(source)
    with psycopg.connect(target_url, connect_timeout=20) as target:
        target_counts = table_counts(target)
    if source_counts != target_counts:
        missing = sorted(set(source_counts) - set(target_counts))
        extra = sorted(set(target_counts) - set(source_counts))
        changed = sorted(
            name for name in set(source_counts) & set(target_counts)
            if source_counts[name] != target_counts[name]
        )
        print(f"Validação falhou. Ausentes={missing}; extras={extra}; contagens diferentes={changed}", file=sys.stderr)
        raise SystemExit(1)
    print(f"Validação aprovada: {len(source_counts)} tabelas públicas e {sum(source_counts.values())} linhas; contagens idênticas.")

if __name__ == "__main__":
    main()
