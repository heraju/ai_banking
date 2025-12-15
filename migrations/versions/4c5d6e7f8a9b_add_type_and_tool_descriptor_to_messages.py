"""Add type and tool_descriptor to messages

Revision ID: 4c5d6e7f8a9b
Revises: 3b4c5d6e7f8a
Create Date: 2025-12-12 21:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '4c5d6e7f8a9b'
down_revision: Union[str, None] = '3b4c5d6e7f8a'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Add type column with default value 'text'
    op.add_column('messages', sa.Column('type', sa.String(length=20), nullable=False, server_default='text'))
    
    # Add tool_descriptor column as JSONB (nullable)
    op.add_column('messages', sa.Column('tool_descriptor', postgresql.JSONB(astext_type=sa.Text()), nullable=True))


def downgrade() -> None:
    # Remove the columns
    op.drop_column('messages', 'tool_descriptor')
    op.drop_column('messages', 'type')
