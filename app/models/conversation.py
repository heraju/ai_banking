from sqlalchemy import Column, String, DateTime, ForeignKey, func
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import relationship
import uuid
from typing import Optional, Dict, Any
from datetime import datetime

from app.database import Base


class Conversation(Base):
    __tablename__ = "conversations"
    
    id: uuid.UUID = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=func.gen_random_uuid()
    )
    user_id: uuid.UUID = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False
    )
    meta_data: Optional[Dict[str, Any]] = Column("metadata", JSONB, nullable=True)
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
    
    # Relationship
    user = relationship("User", backref="conversations")
    
    def __repr__(self) -> str:
        return f"<Conversation(id={self.id}, user_id={self.user_id})>"
