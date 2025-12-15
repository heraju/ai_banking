from pydantic import BaseModel, Field, model_validator
from typing import Optional, Dict, Any, Literal
from uuid import UUID
from datetime import datetime


class MessageCreate(BaseModel):
    """Schema for creating a message"""
    conversation_id: UUID = Field(..., description="Conversation ID")
    message: Optional[str] = Field(None, description="Message content (optional when type is 'tool_call')")
    role: str = Field(..., max_length=50, description="Message role: user, assistant, system, etc.")
    type: Literal["text", "rich_text", "tool_call", "html"] = Field(
        default="text",
        description="Message type: text, rich_text, tool_call, or html"
    )
    tool_descriptor: Optional[Dict[str, Any]] = Field(
        None,
        description="Tool descriptor (JSON) - used when type is 'tool_call'"
    )
    
    @model_validator(mode='after')
    def validate_message_required(self):
        """Validate that message is provided unless type is 'tool_call'"""
        if self.type != "tool_call" and not self.message:
            raise ValueError("Message is required when type is not 'tool_call'")
        return self


class MessageResponse(BaseModel):
    """Schema for message response"""
    id: UUID
    conversation_id: UUID
    message: Optional[str]
    role: str
    type: str
    tool_descriptor: Optional[Dict[str, Any]]
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True
        json_encoders = {
            UUID: str,
            datetime: lambda v: v.isoformat()
        }


class MessageFilter(BaseModel):
    """Schema for filtering messages"""
    conversation_id: Optional[UUID] = Field(None, description="Filter by conversation ID")
