"""Make message optional

Revision ID: 5d6e7f8a9b0c
Revises: 4c5d6e7f8a9b
Create Date: 2025-12-12 22:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '5d6e7f8a9b0c'
down_revision: Union[str, None] = '4c5d6e7f8a9b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Make message column nullable (optional)
    op.alter_column('messages', 'message',
                    existing_type=sa.Text(),
                    nullable=True)


def downgrade() -> None:
    # Make message column required again
    # Note: This will fail if there are NULL values in the database
    op.alter_column('messages', 'message',
                    existing_type=sa.Text(),
                    nullable=False)
