"""Add stage_timings_json column to query_logs for step-level waterfall telemetry.

Revision ID: 0003_step_telemetry
Revises: 0002_peak_enhancements
Create Date: 2026-12-11
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0003_step_telemetry"
down_revision: Union[str, None] = "0002_peak_enhancements"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "query_logs",
        sa.Column("stage_timings_json", sa.JSON(), nullable=False, server_default="{}"),
    )


def downgrade() -> None:
    op.drop_column("query_logs", "stage_timings_json")
