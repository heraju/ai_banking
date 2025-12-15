from sqlalchemy import Column, String, Text, DateTime, ForeignKey, func
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import relationship
import uuid
from typing import Optional, Dict, Any
from datetime import datetime

from app.database import Base


class Message(Base):
    __tablename__ = "messages"
    
    id: uuid.UUID = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=func.gen_random_uuid()
    )
    conversation_id: uuid.UUID = Column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False
    )
    message: Optional[str] = Column(Text, nullable=True)
    role: str = Column(String(50), nullable=False)  # "user", "assistant", "system", etc.
    type: str = Column(
        String(20),
        nullable=False,
        default="text",
        server_default="text"
    )  # "text", "rich_text", "tool_call", "html"
    tool_descriptor: Optional[Dict[str, Any]] = Column(JSONB, nullable=True)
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
    conversation = relationship("Conversation", backref="messages")
    
    def __repr__(self) -> str:
        return f"<Message(id={self.id}, conversation_id={self.conversation_id}, role={self.role}, type={self.type})>"
