"""Persistent metadata database layer (SQLAlchemy 2.0: SQLite local default & PostgreSQL ready)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import DateTime, Integer, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from core.config import get_settings


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class DatasetRow(Base):
    __tablename__ = "datasets"

    dataset_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_format: Mapped[str] = mapped_column(String(32), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    fingerprint_engine: Mapped[str] = mapped_column(String(64), default="python_hashlib")
    parquet_path: Mapped[str] = mapped_column(Text, nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    column_count: Mapped[int] = mapped_column(Integer, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class ArtifactRow(Base):
    """Generic typed JSON artifact table for profiles, EDA, hypotheses, stats, causal, modeling, verification, reports, benchmarks."""

    __tablename__ = "research_artifacts"

    artifact_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    artifact_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dataset_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    investigation_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    status: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now
    )


class AuditLogRow(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    actor: Mapped[str] = mapped_column(String(128), nullable=False)
    entity_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    detail_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now)


class DatabaseManager:
    """Thread-safe SQLAlchemy session factory supporting SQLite and PostgreSQL."""

    def __init__(self, database_url: str | None = None) -> None:
        url = database_url or get_settings().database_url
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.database_url = url
        self.engine = create_engine(url, future=True, connect_args=connect_args)
        self.SessionLocal = sessionmaker(
            bind=self.engine, autoflush=False, autocommit=False, expire_on_commit=False
        )
        Base.metadata.create_all(self.engine)

    def session(self) -> Session:
        return self.SessionLocal()

    def save_dataset(self, metadata: dict[str, Any]) -> None:
        with self.session() as db:
            row = DatasetRow(**metadata)
            db.merge(row)
            db.commit()

    def list_datasets(self) -> list[DatasetRow]:
        with self.session() as db:
            stmt = select(DatasetRow).order_by(DatasetRow.created_at.desc())
            return list(db.scalars(stmt).all())

    def get_dataset(self, dataset_id: str) -> DatasetRow | None:
        with self.session() as db:
            return db.get(DatasetRow, dataset_id)

    def delete_dataset(self, dataset_id: str) -> bool:
        with self.session() as db:
            row = db.get(DatasetRow, dataset_id)
            if not row:
                return False
            db.delete(row)
            db.commit()
            return True

    def save_artifact(
        self,
        artifact_id: str,
        artifact_type: str,
        payload_json: str,
        dataset_id: str | None = None,
        investigation_id: str | None = None,
        status: str | None = None,
    ) -> None:
        with self.session() as db:
            existing = db.get(ArtifactRow, artifact_id)
            if existing:
                existing.payload_json = payload_json
                existing.status = status
                existing.updated_at = _utc_now()
            else:
                db.add(
                    ArtifactRow(
                        artifact_id=artifact_id,
                        artifact_type=artifact_type,
                        dataset_id=dataset_id,
                        investigation_id=investigation_id,
                        status=status,
                        payload_json=payload_json,
                    )
                )
            db.commit()

    def get_artifact(self, artifact_id: str) -> ArtifactRow | None:
        with self.session() as db:
            return db.get(ArtifactRow, artifact_id)

    def get_latest_artifact(
        self, artifact_type: str, dataset_id: str | None = None
    ) -> ArtifactRow | None:
        with self.session() as db:
            stmt = select(ArtifactRow).where(ArtifactRow.artifact_type == artifact_type)
            if dataset_id is not None:
                stmt = stmt.where(ArtifactRow.dataset_id == dataset_id)
            stmt = stmt.order_by(ArtifactRow.created_at.desc()).limit(1)
            return db.scalars(stmt).first()

    def list_artifacts(
        self,
        artifact_type: str,
        dataset_id: str | None = None,
        investigation_id: str | None = None,
        limit: int = 100,
    ) -> list[ArtifactRow]:
        with self.session() as db:
            stmt = select(ArtifactRow).where(ArtifactRow.artifact_type == artifact_type)
            if dataset_id is not None:
                stmt = stmt.where(ArtifactRow.dataset_id == dataset_id)
            if investigation_id is not None:
                stmt = stmt.where(ArtifactRow.investigation_id == investigation_id)
            stmt = stmt.order_by(ArtifactRow.created_at.desc()).limit(limit)
            return list(db.scalars(stmt).all())

    def log_audit(
        self, event_type: str, actor: str, detail_json: str, entity_id: str | None = None
    ) -> None:
        with self.session() as db:
            db.add(
                AuditLogRow(
                    event_type=event_type,
                    actor=actor,
                    entity_id=entity_id,
                    detail_json=detail_json,
                )
            )
            db.commit()

    def list_audit_logs(self, limit: int = 50) -> list[AuditLogRow]:
        with self.session() as db:
            stmt = select(AuditLogRow).order_by(AuditLogRow.created_at.desc()).limit(limit)
            return list(db.scalars(stmt).all())

    def get_overview_counts(self) -> dict[str, int]:
        with self.session() as db:
            total_datasets = db.scalar(select(func.count(DatasetRow.dataset_id))) or 0
            completed_investigations = (
                db.scalar(
                    select(func.count(ArtifactRow.artifact_id)).where(
                        ArtifactRow.artifact_type == "investigation",
                        ArtifactRow.status == "completed",
                    )
                )
                or 0
            )
            active_investigations = (
                db.scalar(
                    select(func.count(ArtifactRow.artifact_id)).where(
                        ArtifactRow.artifact_type == "investigation",
                        ArtifactRow.status.in_(["queued", "running"]),
                    )
                )
                or 0
            )
            discovered_hypotheses = (
                db.scalar(
                    select(func.count(ArtifactRow.artifact_id)).where(
                        ArtifactRow.artifact_type == "hypothesis"
                    )
                )
                or 0
            )
            verified_findings = (
                db.scalar(
                    select(func.count(ArtifactRow.artifact_id)).where(
                        ArtifactRow.artifact_type == "verification",
                        ArtifactRow.status.in_(["supported", "partially_supported"]),
                    )
                )
                or 0
            )
            rejected_hypotheses = (
                db.scalar(
                    select(func.count(ArtifactRow.artifact_id)).where(
                        ArtifactRow.artifact_type == "verification",
                        ArtifactRow.status == "rejected",
                    )
                )
                or 0
            )
            experiments = (
                db.scalar(
                    select(func.count(ArtifactRow.artifact_id)).where(
                        ArtifactRow.artifact_type.in_(["statistical_experiment", "modeling_run"])
                    )
                )
                or 0
            )
            return {
                "total_datasets": int(total_datasets),
                "completed_investigations": int(completed_investigations),
                "active_experiments": int(active_investigations + experiments),
                "discovered_hypotheses": int(discovered_hypotheses),
                "verified_findings": int(verified_findings),
                "rejected_hypotheses": int(rejected_hypotheses),
            }


_default_db: DatabaseManager | None = None


def get_db(database_url: str | None = None) -> DatabaseManager:
    global _default_db
    if database_url is not None:
        return DatabaseManager(database_url)
    if _default_db is None:
        _default_db = DatabaseManager()
    return _default_db
