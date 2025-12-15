"""Remove role and title from conversations

Revision ID: 2a3b4c5d6e7f
Revises: 1f0fd2551045
Create Date: 2025-12-12 19:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '2a3b4c5d6e7f'
down_revision: Union[str, None] = '1f0fd2551045'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Drop role and title columns from conversations table
    op.drop_column('conversations', 'role')
    op.drop_column('conversations', 'title')


def downgrade() -> None:
    # Re-add role and title columns
    op.add_column('conversations', sa.Column('role', sa.String(length=50), nullable=False, server_default='assistant'))
    op.add_column('conversations', sa.Column('title', sa.String(length=255), nullable=True))
    # Remove server default after adding (optional, for clean state)
    op.alter_column('conversations', 'role', server_default=None)
