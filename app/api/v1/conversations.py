from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List

from app.database import get_db
from app.use_cases.conversation_use_case import ConversationUseCase
from app.schemas.conversation import ConversationCreate, ConversationResponse

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.post(
    "/",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a conversation"
)
async def create_conversation(
    conversation_data: ConversationCreate,
    db: AsyncSession = Depends(get_db)
) -> ConversationResponse:
    """
    Create a new conversation.
    
    Accepts either:
    - user_id: UUID of an existing user
    - identifier: User identifier (will create user if not exists)
    
    If both are provided, user_id takes precedence.
    """
    try:
        use_case = ConversationUseCase(db)
        return await use_case.create_conversation(conversation_data)
    except ValueError as e:
        # Check if it's a unique constraint violation (409) or not found (404)
        error_msg = str(e)
        if "already exists" in error_msg.lower():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=error_msg
            )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=error_msg
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error creating conversation: {str(e)}"
        )
