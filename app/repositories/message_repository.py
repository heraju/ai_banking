from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import joinedload
from typing import Optional, List
from uuid import UUID
from datetime import datetime

from app.models.message import Message
from app.models.conversation import Conversation
from app.schemas.message import MessageCreate, MessageFilter


class MessageRepository:
    """Repository for message operations"""
    
    def __init__(self, session: AsyncSession):
        self.session = session
    
    async def create(self, message_data: MessageCreate) -> Message:
        """Create a new message"""
        message = Message(
            conversation_id=message_data.conversation_id,
            message=message_data.message,
            role=message_data.role,
            type=message_data.type,
            tool_descriptor=message_data.tool_descriptor
        )
        self.session.add(message)
        await self.session.commit()
        await self.session.refresh(message)
        return message
    
    async def get_by_id(self, message_id: UUID) -> Optional[Message]:
        """Get message by ID"""
        result = await self.session.execute(
            select(Message)
            .where(Message.id == message_id)
            .options(joinedload(Message.conversation))
        )
        return result.scalar_one_or_none()
    
    async def list(
        self,
        filters: Optional[MessageFilter] = None
    ) -> List[Message]:
        """List messages with optional filters"""
        query = select(Message).options(joinedload(Message.conversation))
        
        if filters and filters.conversation_id:
            query = query.where(Message.conversation_id == filters.conversation_id)
        
        # Order by created_at ascending (oldest first)
        query = query.order_by(Message.created_at.asc())
        
        result = await self.session.execute(query)
        return list(result.scalars().all())
    
    async def get_messages_after(
        self,
        after_timestamp: datetime,
        conversation_id: Optional[UUID] = None
    ) -> List[Message]:
        """Get messages created after a specific timestamp"""
        # Expire all objects to force fresh query from database
        self.session.expire_all()
        
        query = select(Message).where(Message.created_at > after_timestamp)
        
        if conversation_id:
            query = query.where(Message.conversation_id == conversation_id)
        
        # Order by created_at ascending
        query = query.order_by(Message.created_at.asc())
        
        result = await self.session.execute(query)
        return list(result.scalars().all())
