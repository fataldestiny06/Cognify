"""Add student misconception state and evidence records tables.

Revision ID: 000000000003
Revises: 000000000002
Create Date: 2026-09-30
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "000000000003"
down_revision = "000000000002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── Table: student_misconceptions ──
    op.create_table(
        "student_misconceptions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("student_id", sa.String(length=100), nullable=False),
        sa.Column("misconception_id", sa.String(length=32), nullable=False),
        sa.Column("belief", sa.Float(), nullable=False, server_default="0.20"),
        sa.Column("evidence_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="suspected"),
        sa.Column(
            "last_observed_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("student_id", "misconception_id", name="uq_student_misconception"),
    )
    op.create_index(
        "ix_student_misconceptions_student_id",
        "student_misconceptions",
        ["student_id"],
        unique=False,
    )
    op.create_index(
        "ix_student_misconceptions_misconception_id",
        "student_misconceptions",
        ["misconception_id"],
        unique=False,
    )

    # ── Table: misconception_evidence_records ──
    op.create_table(
        "misconception_evidence_records",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("student_id", sa.String(length=100), nullable=False),
        sa.Column("misconception_id", sa.String(length=32), nullable=False),
        sa.Column("source_question_id", sa.String(length=100), nullable=True),
        sa.Column("observed_error", sa.Text(), nullable=False),
        sa.Column("reasoning_step", sa.Text(), nullable=True),
        sa.Column("prior_belief", sa.Float(), nullable=False),
        sa.Column("posterior_belief", sa.Float(), nullable=False),
        sa.Column("confidence_delta", sa.Float(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_misconception_evidence_student_id",
        "misconception_evidence_records",
        ["student_id"],
        unique=False,
    )
    op.create_index(
        "ix_misconception_evidence_misconception_id",
        "misconception_evidence_records",
        ["misconception_id"],
        unique=False,
    )

    # Enable RLS on Postgres
    if op.get_bind().dialect.name == "postgresql":
        op.execute("ALTER TABLE public.student_misconceptions ENABLE ROW LEVEL SECURITY")
        op.execute("ALTER TABLE public.misconception_evidence_records ENABLE ROW LEVEL SECURITY")


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute("ALTER TABLE public.misconception_evidence_records DISABLE ROW LEVEL SECURITY")
        op.execute("ALTER TABLE public.student_misconceptions DISABLE ROW LEVEL SECURITY")

    op.drop_index(
        "ix_misconception_evidence_misconception_id",
        table_name="misconception_evidence_records",
    )
    op.drop_index(
        "ix_misconception_evidence_student_id",
        table_name="misconception_evidence_records",
    )
    op.drop_table("misconception_evidence_records")

    op.drop_index(
        "ix_student_misconceptions_misconception_id",
        table_name="student_misconceptions",
    )
    op.drop_index(
        "ix_student_misconceptions_student_id",
        table_name="student_misconceptions",
    )
    op.drop_table("student_misconceptions")
