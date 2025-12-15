from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload, joinedload
from typing import Optional, List
from uuid import UUID

from app.models.conversation import Conversation
from app.models.user import User
from app.schemas.conversation import ConversationCreate, ConversationFilter


class ConversationRepository:
    """Repository for conversation operations"""
    
    def __init__(self, session: AsyncSession):
        self.session = session
    
    async def create(self, conversation_data: ConversationCreate, user_id: UUID) -> Conversation:
        """Create a new conversation"""
        conversation = Conversation(
            user_id=user_id,
            meta_data=conversation_data.metadata
        )
        self.session.add(conversation)
        await self.session.commit()
        await self.session.refresh(conversation)
        return conversation
    
    async def get_by_id(self, conversation_id: UUID) -> Optional[Conversation]:
        """Get conversation by ID"""
        result = await self.session.execute(
            select(Conversation)
            .where(Conversation.id == conversation_id)
            .options(joinedload(Conversation.user))
        )
        return result.scalar_one_or_none()
    
    async def list(
        self,
        filters: Optional[ConversationFilter] = None
    ) -> List[Conversation]:
        """List conversations with optional filters"""
        query = select(Conversation).options(joinedload(Conversation.user))
        
        if filters:
            if filters.user_id:
                query = query.where(Conversation.user_id == filters.user_id)
            elif filters.identifier:
                # Join with users table to filter by identifier
                query = query.join(User).where(User.identifier == filters.identifier)
        
        result = await self.session.execute(query)
        return list(result.scalars().all())
