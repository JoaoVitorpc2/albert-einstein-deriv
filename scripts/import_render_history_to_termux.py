#!/usr/bin/env python3
"""Import Render/Neon PostgreSQL history into the persistent Termux SQLite DB.

The source URL is requested without echo and is never written to disk or logged.
Existing forecasts and trade outcomes are kept; imported neural session states
replace the newly-created local state for the same (client_id, symbol).
"""
from __future__ import annotations

import base64
import getpass
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = Path.home() / ".local" / "share" / "albert-einstein-ai"
TABLES = (
    ("neural_states", "updated_at", ("client_id", "symbol")),
    ("forecasts", "created_at", ("forecast_id",)),
    ("trade_outcomes", "settled_at", ("client_id", "symbol", "contract_id")),
)
REQUIRED_COLUMNS = {
    "neural_states": {"client_id", "symbol", "state_json", "architecture_version", "updated_at"},
    "forecasts": {
        "forecast_id", "client_id", "symbol", "seq", "created_at",
        "p_even", "p_odd", "prediction", "modules_json",
    },
    "trade_outcomes": {
        "client_id", "symbol", "contract_id", "direction",
        "stake", "profit", "outcome", "settled_at",
    },
}


def postgres_environment(connection_url: str) -> dict[str, str]:
    parsed = urlsplit(connection_url.strip())
    if parsed.scheme not in {"postgres", "postgresql"}:
        raise ValueError("A conexão precisa começar com postgres:// ou postgresql://.")
    if not parsed.hostname or not parsed.path.strip("/") or not parsed.username:
        raise ValueError("A connection string não contém host, banco e usuário.")
    query = parse_qs(parsed.query)
    env = os.environ.copy()
    env.update({
        "PGHOST": parsed.hostname,
        "PGPORT": str(parsed.port or 5432),
        "PGDATABASE": unquote(parsed.path.lstrip("/")),
        "PGUSER": unquote(parsed.username),
        "PGPASSWORD": unquote(parsed.password or ""),
        "PGSSLMODE": query.get("sslmode", ["require"])[0],
        "PGAPPNAME": "albert-einstein-termux-history-import",
    })
    for key in ("sslrootcert", "sslcert", "sslkey"):
        if key in query:
            env["PG" + key.upper()] = query[key][0]
    return env


def psql_text(env: dict[str, str], sql: str) -> str:
    completed = subprocess.run(
        ["psql", "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1", "-c", sql],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode:
        reason = " ".join((completed.stderr or "").split())[:280]
        raise RuntimeError(reason or "O PostgreSQL recusou a consulta.")
    return completed.stdout.strip()


def sql_text_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def source_client_candidates(env: dict[str, str], limit: int = 25) -> list[dict[str, object]]:
    sql = f"""SELECT row_to_json(candidate)::text
              FROM (
                  SELECT client_id, COUNT(*) AS forecast_count,
                         STRING_AGG(DISTINCT symbol, ', ' ORDER BY symbol) AS symbols,
                         MAX(created_at) AS latest
                  FROM public.forecasts
                  GROUP BY client_id
                  ORDER BY COUNT(*) DESC, MAX(created_at) DESC
                  LIMIT {max(1, min(100, int(limit)))}
              ) AS candidate;"""
    output = psql_text(env, sql)
    candidates = []
    for line in output.splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict) and item.get("client_id"):
            candidates.append(item)
    return candidates


def source_table_count(env: dict[str, str], table: str, client_id: str) -> int | None:
    exists = psql_text(env, f"SELECT to_regclass('public.{table}') IS NOT NULL;")
    if exists.lower() not in {"t", "true"}:
        return None
    client_filter = sql_text_literal(client_id)
    return int(
        psql_text(
            env,
            f"SELECT COUNT(*) FROM public.{table} WHERE client_id={client_filter};",
        ) or "0"
    )


def decode_copy_json_line(value: str) -> dict[str, object] | None:
    """Decode one base64-encoded JSON row emitted by PostgreSQL COPY."""
    decoded = base64.b64decode(value.strip(), validate=True).decode("utf-8")
    row = json.loads(decoded)
    return row if isinstance(row, dict) else None


def stream_source_rows(
    env: dict[str, str], table: str, sort_column: str, client_id: str
):
    # The table and sort-column names are constants; client_id is SQL-escaped.
    client_filter = sql_text_literal(client_id)
    # COPY's default text format escapes backslashes. Export base64 so JSON
    # strings containing quotes/backslashes survive transport byte-for-byte.
    sql = (
        f"COPY (SELECT replace(encode(convert_to(row_to_json(source_row)::text, 'UTF8'), 'base64'), E'\\n', '') "
        f"FROM public.{table} AS source_row "
        f"WHERE source_row.client_id={client_filter} "
        f"ORDER BY source_row.{sort_column} NULLS FIRST) TO STDOUT"
    )
    process = subprocess.Popen(
        ["psql", "-X", "-q", "-A", "-t", "-v", "ON_ERROR_STOP=1", "-c", sql],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    for line in process.stdout:
        value = line.strip()
        if not value:
            continue
        row = decode_copy_json_line(value)
        if row is not None:
            yield row
    stderr = process.stderr.read() if process.stderr is not None else ""
    return_code = process.wait()
    if return_code:
        reason = " ".join((stderr or "").split())[:280]
        raise RuntimeError(reason or f"Falha ao ler a tabela {table} do PostgreSQL.")


def sqlite_columns(connection: sqlite3.Connection, table: str) -> list[str]:
    rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
    return [str(row[1]) for row in rows]


def sqlite_value(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if isinstance(value, bool):
        return int(value)
    return value


def insert_sql(table: str, columns: list[str]) -> str:
    quoted_columns = ", ".join(f'"{column}"' for column in columns)
    placeholders = ", ".join("?" for _ in columns)
    if table != "neural_states":
        return f'INSERT OR IGNORE INTO "{table}" ({quoted_columns}) VALUES ({placeholders})'
    updates = [column for column in columns if column not in {"client_id", "symbol"}]
    update_sql = ", ".join(f'"{column}"=excluded."{column}"' for column in updates)
    return (
        f'INSERT INTO "{table}" ({quoted_columns}) VALUES ({placeholders}) '
        f'ON CONFLICT(client_id, symbol) DO UPDATE SET {update_sql}'
    )


def backup_local_database(connection: sqlite3.Connection, database_path: Path) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup_path = database_path.with_name(database_path.name + f".before-render-import-{stamp}.bak")
    target = sqlite3.connect(str(backup_path))
    try:
        connection.backup(target)
        target.commit()
    finally:
        target.close()
    return backup_path


def configure_termux_paths() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not os.getenv("NEURAL_STATE_PATH"):
        os.environ["NEURAL_STATE_PATH"] = str(DATA_DIR / "neural_state.json")
    if not os.getenv("NEURAL_DB_PATH"):
        os.environ["NEURAL_DB_PATH"] = str(DATA_DIR / "predictions.sqlite3")


def run_import(source_url: str, client_id: str) -> dict[str, object]:
    configure_termux_paths()
    try:
        import main
    except Exception as exc:
        raise RuntimeError(
            "Não consegui inicializar o banco local do projeto. "
            "Execute o importador com .venv/bin/python dentro da pasta do repositório."
        ) from exc

    registry = main.NEURAL
    if registry.db is None or registry.db_backend != "sqlite":
        raise RuntimeError("O importador só pode gravar no SQLite local do Termux.")
    connection = registry.db.connection
    database_path = Path(registry.db_path).expanduser().resolve()
    backup_path = backup_local_database(connection, database_path)
    env = postgres_environment(source_url)

    # Confirma a autenticação antes de criar/alterar qualquer dado local.
    psql_text(env, "SELECT 1;")
    available_ids = {
        str(item["client_id"])
        for item in source_client_candidates(env, limit=100)
    }
    if client_id not in available_ids:
        raise ValueError("O identificador escolhido não foi encontrado na tabela forecasts do Render.")
    result: dict[str, object] = {
        "backup": str(backup_path),
        "database": str(database_path),
        "tables": {},
        "client_id": client_id,
    }

    for table, sort_column, conflict_keys in TABLES:
        source_count = source_table_count(env, table, client_id)
        if source_count is None:
            result["tables"][table] = {"source": "not_found", "imported": 0}
            continue

        local_cols = sqlite_columns(connection, table)
        required = REQUIRED_COLUMNS[table]
        if not required.issubset(set(local_cols)):
            raise RuntimeError(f"O schema SQLite local da tabela {table} está incompleto.")

        imported = 0
        read_count = 0
        cursor = None
        insert_statement = None
        target_columns: list[str] = []
        batch: list[tuple[object, ...]] = []

        connection.execute("BEGIN IMMEDIATE")
        try:
            for row in stream_source_rows(env, table, sort_column, client_id):
                read_count += 1
                if insert_statement is None:
                    target_columns = [column for column in local_cols if column in row]
                    if not required.issubset(set(target_columns)):
                        missing = ", ".join(sorted(required - set(target_columns)))
                        raise RuntimeError(f"A tabela {table} no Render não contém: {missing}.")
                    insert_statement = insert_sql(table, target_columns)
                    cursor = connection.cursor()

                batch.append(tuple(sqlite_value(row.get(column)) for column in target_columns))
                if len(batch) >= 400:
                    before = connection.total_changes
                    cursor.executemany(insert_statement, batch)
                    imported += connection.total_changes - before
                    batch.clear()

            if read_count != source_count:
                raise RuntimeError(
                    f"A leitura de {table} retornou {read_count} linhas, "
                    f"mas a origem informou {source_count}. A transação foi cancelada."
                )
            if batch and cursor is not None and insert_statement is not None:
                before = connection.total_changes
                cursor.executemany(insert_statement, batch)
                imported += connection.total_changes - before
            connection.commit()
        except Exception:
            connection.rollback()
            raise

        result["tables"][table] = {
            "source": source_count,
            "read": read_count,
            "imported_or_updated": imported,
        }

    # Summaries confirm the client IDs that the browser can restore automatically.
    summary = connection.execute(
        """SELECT symbol, COUNT(*) AS total, COUNT(DISTINCT client_id) AS clients
           FROM forecasts GROUP BY symbol ORDER BY total DESC"""
    ).fetchall()
    result["forecast_summary"] = [
        {"symbol": row[0], "total": int(row[1]), "clients": int(row[2])}
        for row in summary
    ]
    registry.model_state_saved = True
    registry.prediction_db_saved = True
    registry.model_state_error = None
    registry.prediction_db_error = None
    connection.commit()
    return result


def main_cli() -> int:
    if shutil.which("psql") is None:
        print("Falta o cliente PostgreSQL. No Termux, execute: pkg install postgresql")
        return 2

    print("Importação do histórico antigo do Render/Neon para o SQLite persistente do Termux.")
    print("Use a connection string DIRECT/externa do banco antigo. Ela não será exibida nem salva.")
    source_url = getpass.getpass("Connection string PostgreSQL antiga: ").strip()
    if not source_url:
        print("Nenhuma connection string foi informada.")
        return 2

    try:
        env = postgres_environment(source_url)
        psql_text(env, "SELECT 1;")
        candidates = source_client_candidates(env, limit=100)
        if not candidates:
            print("Nenhum identificador com previsões foi encontrado na tabela forecasts.")
            return 1
        print("\nIdentificadores encontrados no Render:")
        for index, item in enumerate(candidates, start=1):
            print(
                f"{index}) {item['client_id']} · "
                f"{int(item.get('forecast_count') or 0):,} previsões · "
                f"ativos: {item.get('symbols') or '—'}"
            )
        if len(candidates) == 1:
            selected_client = str(candidates[0]["client_id"])
            print("Somente um identificador encontrado; ele será importado.")
        else:
            choice = input(
                "\nDigite o número da sessão que contém suas aproximadamente 11 mil previsões: "
            ).strip()
            if not choice.isdigit() or not 1 <= int(choice) <= len(candidates):
                print("Seleção inválida. Nenhum dado local foi alterado.")
                return 2
            selected_client = str(candidates[int(choice) - 1]["client_id"])
        result = run_import(source_url, selected_client)
    except Exception as exc:
        print("Importação não concluída:", " ".join(str(exc).split())[:400])
        print("O backup local anterior continua preservado.")
        return 1

    print("\nImportação concluída.")
    print("Backup local:", result["backup"])
    print("Banco Termux:", result["database"])
    print("Sessão importada:", result["client_id"])
    for table, values in result["tables"].items():
        if values.get("source") == "not_found":
            print(f"- {table}: não existe no banco de origem; ignorada.")
        else:
            print(
                f"- {table}: {values.get('source', 0)} na origem; "
                f"{values.get('imported_or_updated', 0)} inseridas/atualizadas."
            )
    summary = result.get("forecast_summary", [])
    if summary:
        print("\nPrevisões disponíveis por ativo:")
        for item in summary:
            print(
                f"- {item['symbol']}: {item['total']:,} previsões "
                f"({item['clients']} identificador(es) de sessão)"
            )
    else:
        print("\nNenhuma previsão foi encontrada na origem. Verifique se escolheu o banco correto.")
    print("\nReinicie o servidor Termux e atualize o painel. O painel selecionará automaticamente")
    print("o identificador antigo com o histórico mais completo para cada ativo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli())
