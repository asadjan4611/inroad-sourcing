"""industry definitions: seeded_at, set once an industry's seed has run

A seed that found nothing stores no lead, so the stored leads alone cannot
say it ran; this column does, and the seed is never paid for twice.

Revision ID: a7c2e9d4b1f3
Revises: ce845d398fc8
Create Date: 2026-12-26

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "a7c2e9d4b1f3"
down_revision: str | Sequence[str] | None = "ce845d398fc8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SCHEMA = "sourcing"
TABLE = "industry_definitions"


def upgrade() -> None:
    op.add_column(
        TABLE,
        sa.Column("seeded_at", sa.DateTime(timezone=True), nullable=True),
        schema=SCHEMA,
    )


def downgrade() -> None:
    op.drop_column(TABLE, "seeded_at", schema=SCHEMA)
