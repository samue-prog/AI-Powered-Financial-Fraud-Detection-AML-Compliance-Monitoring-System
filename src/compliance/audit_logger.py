import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel
from sqlalchemy import Engine, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from config.settings import settings


class ComplianceBase(DeclarativeBase):
    pass


def create_compliance_engine(db_url: Optional[str] = None) -> Engine:
    url = db_url or settings.DATABASE_URL
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, future=True)


class AuditLogORM(ComplianceBase):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    audit_id: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    timestamp: Mapped[str] = mapped_column(String(64), index=True)
    actor: Mapped[str] = mapped_column(String(120))
    event_type: Mapped[str] = mapped_column(String(80), index=True)
    entity_id: Mapped[str] = mapped_column(String(120), index=True)
    details_json: Mapped[str] = mapped_column(Text)
    prev_hash: Mapped[str] = mapped_column(String(64))
    record_hash: Mapped[str] = mapped_column(String(64))


class AuditLogEntry(BaseModel):
    audit_id: str
    timestamp: str
    actor: str
    event_type: str
    entity_id: str
    details: Dict[str, Any]
    prev_hash: str
    record_hash: str


class AuditLogger:
    """Append-only, SHA-256 hash-chained audit trail for regulatory compliance."""

    GENESIS_HASH = "0" * 64

    def __init__(
        self,
        db_url: Optional[str] = None,
        engine: Optional[Engine] = None,
    ) -> None:
        self.engine = engine or create_compliance_engine(db_url)
        ComplianceBase.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    @staticmethod
    def _compute_hash(
        prev_hash: str,
        timestamp: str,
        actor: str,
        event_type: str,
        entity_id: str,
        details_json: str,
    ) -> str:
        payload = f"{prev_hash}|{timestamp}|{actor}|{event_type}|{entity_id}|{details_json}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def log_event(
        self,
        actor: str,
        event_type: str,
        entity_id: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> AuditLogEntry:
        ts = datetime.now(timezone.utc).isoformat()
        audit_id = f"AUD-{uuid.uuid4().hex[:12].upper()}"
        details_dict = details or {}
        details_json = json.dumps(details_dict, sort_keys=True, default=str)

        with Session(self.engine) as session:
            last_row = session.execute(
                select(AuditLogORM).order_by(AuditLogORM.id.desc()).limit(1)
            ).scalar_one_or_none()
            prev_hash = last_row.record_hash if last_row else self.GENESIS_HASH

            record_hash = self._compute_hash(
                prev_hash, ts, actor, event_type, entity_id, details_json
            )
            orm_obj = AuditLogORM(
                audit_id=audit_id,
                timestamp=ts,
                actor=actor,
                event_type=event_type,
                entity_id=entity_id,
                details_json=details_json,
                prev_hash=prev_hash,
                record_hash=record_hash,
            )
            session.add(orm_obj)
            session.commit()

        return AuditLogEntry(
            audit_id=audit_id,
            timestamp=ts,
            actor=actor,
            event_type=event_type,
            entity_id=entity_id,
            details=details_dict,
            prev_hash=prev_hash,
            record_hash=record_hash,
        )

    def get_logs(
        self,
        entity_id: Optional[str] = None,
        event_type: Optional[str] = None,
        limit: int = 100,
    ) -> List[AuditLogEntry]:
        with Session(self.engine) as session:
            stmt = select(AuditLogORM).order_by(AuditLogORM.id.desc()).limit(limit)
            if entity_id:
                stmt = stmt.where(AuditLogORM.entity_id == entity_id)
            if event_type:
                stmt = stmt.where(AuditLogORM.event_type == event_type)
            rows = session.execute(stmt).scalars().all()

        return [
            AuditLogEntry(
                audit_id=r.audit_id,
                timestamp=r.timestamp,
                actor=r.actor,
                event_type=r.event_type,
                entity_id=r.entity_id,
                details=json.loads(r.details_json),
                prev_hash=r.prev_hash,
                record_hash=r.record_hash,
            )
            for r in rows
        ]

    def verify_chain_integrity(self) -> bool:
        """Verifies no historical audit rows were altered or deleted."""
        with Session(self.engine) as session:
            rows = session.execute(select(AuditLogORM).order_by(AuditLogORM.id.asc())).scalars().all()

        expected_prev = self.GENESIS_HASH
        for r in rows:
            if r.prev_hash != expected_prev:
                return False
            recomputed = self._compute_hash(
                r.prev_hash,
                r.timestamp,
                r.actor,
                r.event_type,
                r.entity_id,
                r.details_json,
            )
            if recomputed != r.record_hash:
                return False
            expected_prev = r.record_hash
        return True
