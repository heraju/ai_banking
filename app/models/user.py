from sqlalchemy import Column, String, DateTime, func
from sqlalchemy.dialects.postgresql import UUID
import uuid
from typing import Optional
from datetime import datetime

from app.database import Base


class User(Base):
    __tablename__ = "users"
    
    id: uuid.UUID = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=func.gen_random_uuid()
    )
    identifier: Optional[str] = Column(String(255), nullable=True, unique=True)
    created_at: datetime = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now()
    )
    updated_at: datetime = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now()
    )
    
    __table_args__ = (
        # Note: The original schema had an index on email, but there's no email column
        # If you need email, add the column first, then create the index
    )
    
    def __repr__(self) -> str:
        return f"<User(id={self.id}, identifier={self.identifier})>"
