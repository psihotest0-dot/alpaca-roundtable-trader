"""audit_events has an index on the event type and the time

Revision ID: d2b8f6c1a934
Revises: c9d4e2a7f815
Create Date: 2026-12-27 18:00:00.000000

Every reader of the journal (the daily report, the metrics, the fractional trial, the judges) asks for the
events of one type in a stretch of time, and until now each of them read the whole table, which only grows.
"""

from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "d2b8f6c1a934"
down_revision: Union[str, Sequence[str], None] = "c9d4e2a7f815"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_index("ix_audit_events_type_time", "audit_events", ["event_type", "timestamp"])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_audit_events_type_time", table_name="audit_events")
