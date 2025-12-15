from sqlalchemy.ext.asyncio import AsyncSession
from typing import List, Optional

from app.repositories.user_repository import UserRepository
from app.repositories.conversation_repository import ConversationRepository
from app.schemas.user import UserResponse, UserFilter
from app.schemas.conversation import ConversationResponse, ConversationFilter


class IndexUseCase:
    """Use case for index/list operations"""
    
    def __init__(self, session: AsyncSession):
        self.user_repository = UserRepository(session)
        self.conversation_repository = ConversationRepository(session)
        self.session = session
    
    async def list_users(
        self,
        filters: Optional[UserFilter] = None
    ) -> List[UserResponse]:
        """List users with optional filters"""
        users = await self.user_repository.list(filters)
        return [UserResponse.model_validate(user) for user in users]
    
    async def list_conversations(
        self,
        filters: Optional[ConversationFilter] = None
    ) -> List[ConversationResponse]:
        """List conversations with optional filters"""
        conversations = await self.conversation_repository.list(filters)
        return [ConversationResponse.model_validate(conv) for conv in conversations]
