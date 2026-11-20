"""Where each recording is in the bucket. Recordings already there get an empty key: theirs
stay where they were (imported runs) until they are uploaded again.

Revision ID: 0002
Revises: 0001
Created: 2026-11-20 13:06:12.198073
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("recordings", schema=None) as batch_op:
        batch_op.add_column(sa.Column("object_key", sa.Text(), nullable=False, server_default=""))


def downgrade() -> None:
    with op.batch_alter_table("recordings", schema=None) as batch_op:
        batch_op.drop_column("object_key")
