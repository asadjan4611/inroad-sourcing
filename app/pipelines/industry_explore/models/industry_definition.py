from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, CheckConstraint, DateTime, Text, false, func, text, true
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base


class IndustryDefinition(Base):
    """Every industry Explore covers. `core` ones are sorted together in one
    label scope; one a person asked for (defined by the model, checked by
    code) is sorted for itself alone (label scope = slug)."""

    __tablename__ = "industry_definitions"

    slug: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    blurb: Mapped[str] = mapped_column(Text, nullable=False)
    # [{"slug": "...", "name": "..."}]
    sub_industries: Mapped[list] = mapped_column(JSONB, nullable=False)
    hint_words: Mapped[list] = mapped_column(JSONB, nullable=False)
    # What the person typed first, lowercased; a second ask finds it here.
    asked_as: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    core: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=false())
    open: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=true())
    # [{"name": "...", "url": "...", "why_join": "..."}], reviewed by a person
    communities: Mapped[list] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    # [{"title": "...", "url": "..."}]
    courses: Mapped[list] = mapped_column(JSONB, nullable=False, server_default=text("'[]'::jsonb"))
    # The country or region it was asked for; null means anywhere.
    location: Mapped[str | None] = mapped_column(Text, nullable=True)
    model: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Set once its seed has run, also when the seed found nothing.
    seeded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            "slug ~ '^[a-z0-9][a-z0-9-]{1,59}$'", name="industry_definitions_slug_check"
        ),
    )
