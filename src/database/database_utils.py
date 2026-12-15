"""SQLite connection, transaction, and filesystem-size helpers."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "database" / "waste_project.db"
DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def resolve_db_path(config_path: str | Path = DEFAULT_CONFIG_PATH) -> Path:
    """Read database path from config.yaml, falling back to database/waste_project.db."""
    cfg_p = Path(config_path)
    if cfg_p.exists():
        with cfg_p.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        db_rel = cfg.get("paths", {}).get("database_path")
        if db_rel:
            p = Path(db_rel)
            return p if p.is_absolute() else (cfg_p.resolve().parents[1] / p)
    return DEFAULT_DB_PATH


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign-key enforcement and Row factory."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def transaction(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Context manager providing atomic commit/rollback semantics."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def compute_directory_size(root: str | Path) -> int:
    """Return total size in bytes of all regular files beneath root."""
    root_path = Path(root)
    if not root_path.exists():
        return 0
    return sum(p.stat().st_size for p in root_path.rglob("*") if p.is_file())
