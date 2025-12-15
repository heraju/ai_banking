from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from uuid import UUID
from datetime import datetime


class ConversationCreate(BaseModel):
    """Schema for creating a conversation"""
    user_id: Optional[UUID] = Field(None, description="User ID (if user exists)")
    identifier: Optional[str] = Field(None, description="User identifier (if user doesn't exist by ID)")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")


class ConversationResponse(BaseModel):
    """Schema for conversation response"""
    id: UUID
    user_id: UUID
    metadata: Optional[Dict[str, Any]] = Field(None, alias="meta_data")
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True
        populate_by_name = True


class ConversationFilter(BaseModel):
    """Schema for filtering conversations"""
    user_id: Optional[UUID] = Field(None, description="Filter by user ID")
    identifier: Optional[str] = Field(None, description="Filter by user identifier")
