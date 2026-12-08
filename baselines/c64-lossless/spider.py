"""Prepare Spider prompts and execute bounded read-only SQLite queries."""

import argparse
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import monotonic

MAX_ROWS = 50000
FORBIDDEN_FUNCTIONS = {"load_extension", "readfile", "writefile"}


def authorize(action, parameter, detail, database, source):
    if action == sqlite3.SQLITE_FUNCTION:
        return sqlite3.SQLITE_DENY if detail.lower() in FORBIDDEN_FUNCTIONS else sqlite3.SQLITE_OK
    if action in {sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE}:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute(database, query):
    deadline = monotonic() + 2
    with closing(sqlite3.connect(Path(database).as_uri() + "?mode=ro", uri=True)) as connection:
        connection.text_factory = lambda raw: raw.decode("utf-8", errors="surrogateescape")
        connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
        connection.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 8192)
        connection.set_authorizer(authorize)
        connection.set_progress_handler(lambda: monotonic() >= deadline, 1000)
        rows = []
        result_bytes = 0
        for row in connection.execute(query):
            result_bytes += sum(len(value) * 4 if isinstance(value, str) else
                                len(value) if isinstance(value, bytes) else 8 for value in row)
            if len(rows) >= MAX_ROWS or result_bytes > 2 * 1024 * 1024:
                raise ValueError("Query exceeded the result size limit")
            rows.append(row)
    return rows


def matches(rows, reference, gold_query):
    if re.search(r"\border\s+by\b", gold_query, re.IGNORECASE):
        return rows == reference
    return Counter(rows) == Counter(reference)


def prepare(root, output, smoke):
    schemas = {row["db_id"]: row for row in json.loads((root / "tables.json").read_text())}
    for split, name in (("train_spider", "train"), ("dev", "dev")):
        rows = json.loads((root / f"{split}.json").read_text())
        if smoke:
            rows = rows[: (32 if name == "train" else 4)]
        with (output / f"{name}.jsonl").open("w") as handle:
            for row in rows:
                db_id = row["db_id"]
                database = root / "database" / db_id / f"{db_id}.sqlite"
                if not database.is_file():
                    raise FileNotFoundError(database)
                try:
                    execute(database, row["query"])
                except (sqlite3.Error, ValueError) as exc:
                    print(f"Skipping invalid reference in {split}: {db_id}: {exc}", flush=True)
                    continue
                schema = schemas[db_id]
                columns = [[] for _ in schema["table_names_original"]]
                if len(schema["column_names_original"]) != len(schema["column_types"]):
                    raise ValueError(f"Mismatched schema columns and types for {db_id}")
                for (table_id, column), kind in zip(schema["column_names_original"], schema["column_types"]):
                    if table_id >= 0:
                        columns[table_id].append(f"{column} {kind}")
                definition = "\n".join(
                    f"{table} ({', '.join(fields)})"
                    for table, fields in zip(schema["table_names_original"], columns)
                )
                messages = [
                    {
                        "role": "system",
                        "content": "Answer with one read-only SQLite query. Return <query>SQL</query> "
                        "to inspect results, or <final>SQL</final> to submit. After tool feedback you may revise. "
                        "Submit exactly one tagged query and no other text.",
                    },
                    {"role": "user", "content": f"Schema:\n{definition}\n\nQuestion: {row['question']}"},
                ]
                handle.write(json.dumps({
                    "messages": messages, "gold_sql": row["query"],
                    "metadata": {"database": str(database), "db_id": db_id},
                }, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    prepare(options.root.resolve(), options.output, options.smoke)
