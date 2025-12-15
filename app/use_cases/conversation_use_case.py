from sqlalchemy.ext.asyncio import AsyncSession
from typing import Optional
from uuid import UUID

from app.repositories.user_repository import UserRepository
from app.repositories.conversation_repository import ConversationRepository
from app.schemas.conversation import ConversationCreate, ConversationResponse


class ConversationUseCase:
    """Use case for conversation operations"""
    
    def __init__(self, session: AsyncSession):
        self.user_repository = UserRepository(session)
        self.conversation_repository = ConversationRepository(session)
        self.session = session
    
    async def create_conversation(
        self,
        conversation_data: ConversationCreate
    ) -> ConversationResponse:
        """
        Create a conversation.
        
        Accepts either user_id or identifier to find/create the user.
        If both are provided, user_id takes precedence.
        """
        user_id: Optional[UUID] = None
        
        # If user_id is provided, verify user exists
        if conversation_data.user_id:
            user = await self.user_repository.get_by_id(conversation_data.user_id)
            if user is None:
                raise ValueError(f"User with ID {conversation_data.user_id} not found")
            user_id = user.id
        # If identifier is provided, get or create user
        elif conversation_data.identifier:
            user = await self.user_repository.get_or_create_by_identifier(
                conversation_data.identifier
            )
            user_id = user.id
        else:
            # Create user without identifier
            user = await self.user_repository.get_or_create_by_identifier(None)
            user_id = user.id
        
        # Create conversation
        conversation = await self.conversation_repository.create(
            conversation_data,
            user_id
        )
        
        return ConversationResponse.model_validate(conversation)
