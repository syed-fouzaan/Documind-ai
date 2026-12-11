"""Add parent_content, contextual_content, and bboxes_json to document_chunks.

Revision ID: 0002_peak_enhancements
Revises: 0001_initial_schema
Create Date: 2026-12-11
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002_peak_enhancements"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("document_chunks", sa.Column("parent_content", sa.Text(), nullable=True))
    op.add_column("document_chunks", sa.Column("contextual_content", sa.Text(), nullable=True))
    op.add_column(
        "document_chunks",
        sa.Column("bboxes_json", sa.JSON(), nullable=False, server_default="[]"),
    )


def downgrade() -> None:
    op.drop_column("document_chunks", "bboxes_json")
    op.drop_column("document_chunks", "contextual_content")
    op.drop_column("document_chunks", "parent_content")
