"""SQLAlchemy database models for student misconception state and diagnostic evidence."""
from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, Index, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class StudentMisconception(Base):
    """Tracks a student's probabilistic belief state for a specific misconception."""

    __tablename__ = "student_misconceptions"
    __table_args__ = (
        UniqueConstraint("student_id", "misconception_id", name="uq_student_misconception"),
        Index("ix_student_misconceptions_student_id", "student_id"),
        Index("ix_student_misconceptions_misconception_id", "misconception_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    student_id: Mapped[str] = mapped_column(String(100), nullable=False)
    misconception_id: Mapped[str] = mapped_column(String(32), nullable=False)
    belief: Mapped[float] = mapped_column(Float, default=0.20, nullable=False)
    evidence_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="suspected", nullable=False)
    last_observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class MisconceptionEvidenceRecord(Base):
    """Granular log of observed errors and reasoning flaws linking to misconceptions."""

    __tablename__ = "misconception_evidence_records"
    __table_args__ = (
        Index("ix_misconception_evidence_student_id", "student_id"),
        Index("ix_misconception_evidence_misconception_id", "misconception_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    student_id: Mapped[str] = mapped_column(String(100), nullable=False)
    misconception_id: Mapped[str] = mapped_column(String(32), nullable=False)
    source_question_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    observed_error: Mapped[str] = mapped_column(Text, nullable=False)
    reasoning_step: Mapped[str | None] = mapped_column(Text, nullable=True)
    prior_belief: Mapped[float] = mapped_column(Float, nullable=False)
    posterior_belief: Mapped[float] = mapped_column(Float, nullable=False)
    confidence_delta: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
