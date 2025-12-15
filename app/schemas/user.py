from pydantic import BaseModel, Field
from typing import Optional
from uuid import UUID
from datetime import datetime


class UserCreate(BaseModel):
    """Schema for creating a user"""
    identifier: Optional[str] = Field(None, max_length=255, description="User identifier")


class UserResponse(BaseModel):
    """Schema for user response"""
    id: UUID
    identifier: Optional[str]
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True


class UserFilter(BaseModel):
    """Schema for filtering users"""
    identifier: Optional[str] = Field(None, description="Filter by identifier")
