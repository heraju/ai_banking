from sqlalchemy.ext.asyncio import AsyncSession
from typing import List, Optional
from uuid import UUID

from app.repositories.message_repository import MessageRepository
from app.repositories.conversation_repository import ConversationRepository
from app.schemas.message import MessageCreate, MessageResponse, MessageFilter


class MessageUseCase:
    """Use case for message operations"""
    
    def __init__(self, session: AsyncSession):
        self.message_repository = MessageRepository(session)
        self.conversation_repository = ConversationRepository(session)
        self.session = session
    
    async def create_message(
        self,
        message_data: MessageCreate
    ) -> MessageResponse:
        """
        Create a message.
        
        Verifies that the conversation exists before creating the message.
        """
        # Verify conversation exists
        conversation = await self.conversation_repository.get_by_id(
            message_data.conversation_id
        )
        if conversation is None:
            raise ValueError(
                f"Conversation with ID {message_data.conversation_id} not found"
            )
        
        # Create message
        message = await self.message_repository.create(message_data)
        return MessageResponse.model_validate(message)
    
    async def list_messages(
        self,
        filters: Optional[MessageFilter] = None
    ) -> List[MessageResponse]:
        """List messages with optional filters"""
        messages = await self.message_repository.list(filters)
        return [MessageResponse.model_validate(msg) for msg in messages]
