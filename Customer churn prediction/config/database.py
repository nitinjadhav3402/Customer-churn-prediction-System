"""
MySQL database configuration using SQLAlchemy and PyMySQL.
Reads credentials exclusively from environment variables; never hardcodes passwords.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional
from urllib.parse import quote_plus

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker, declarative_base

from config.config import get_logger

logger = get_logger(__name__)

Base = declarative_base()


@dataclass
class DatabaseConfig:
    host: str
    port: int
    user: str
    password: str
    database: str
    database_url: Optional[str] = None

    @property
    def is_configured(self) -> bool:
        if self.database_url:
            return True
        return bool(self.host and self.user and self.database)

    def build_url(self) -> str:
        if self.database_url:
            return self.database_url
        encoded_user = quote_plus(self.user)
        encoded_pw = quote_plus(self.password)
        return (
            f"mysql+pymysql://{encoded_user}:{encoded_pw}"
            f"@{self.host}:{self.port}/{self.database}?charset=utf8mb4"
        )

    def masked_summary(self) -> dict:
        """Return safe connection metadata without exposing secrets."""
        return {
            "configured": self.is_configured,
            "host": self.host or "(not set)",
            "port": self.port,
            "user": self.user or "(not set)",
            "database": self.database or "(not set)",
            "password_set": bool(self.password) or bool(self.database_url),
        }


def get_database_config() -> DatabaseConfig:
    """Load database settings from environment variables."""
    port_raw = os.getenv("MYSQL_PORT", "3306")
    try:
        port = int(port_raw)
    except ValueError:
        port = 3306

    return DatabaseConfig(
        host=os.getenv("MYSQL_HOST", "").strip(),
        port=port,
        user=os.getenv("MYSQL_USER", "").strip(),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DATABASE", "").strip(),
        database_url=os.getenv("DATABASE_URL", "").strip() or None,
    )


def get_engine(override_config: Optional[DatabaseConfig] = None) -> Optional[Engine]:
    """Create a SQLAlchemy engine if database configuration is present."""
    cfg = override_config or get_database_config()
    if not cfg.is_configured:
        return None
    try:
        engine = create_engine(
            cfg.build_url(),
            pool_pre_ping=True,
            pool_recycle=1800,
            connect_args={"connect_timeout": 5},
        )
        return engine
    except Exception as exc:
        logger.error("Failed to initialize SQLAlchemy engine: %s", type(exc).__name__)
        return None


def test_connection(override_config: Optional[DatabaseConfig] = None) -> tuple[bool, str]:
    """Verify live MySQL connectivity cleanly without exposing credentials."""
    cfg = override_config or get_database_config()
    if not cfg.is_configured:
        return (
            False,
            "MySQL credentials are not configured. Set MYSQL_HOST, MYSQL_PORT, "
            "MYSQL_USER, MYSQL_PASSWORD, and MYSQL_DATABASE in a `.env` file or environment variables.",
        )
    engine = get_engine(cfg)
    if engine is None:
        return False, "Could not create database engine. Verify database configuration format."
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, f"Connected successfully to MySQL database `{cfg.database}` at `{cfg.host}:{cfg.port}`."
    except Exception as exc:
        return False, f"MySQL connection failed ({type(exc).__name__}): {exc}"


def get_session_factory(override_config: Optional[DatabaseConfig] = None):
    """Return a SQLAlchemy sessionmaker bound to the configured engine, or None."""
    engine = get_engine(override_config)
    if engine is None:
        return None
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)
