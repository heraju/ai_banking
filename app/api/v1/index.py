from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List, Optional
from uuid import UUID

from app.database import get_db
from app.use_cases.index_use_case import IndexUseCase
from app.schemas.user import UserResponse, UserFilter
from app.schemas.conversation import ConversationResponse, ConversationFilter

router = APIRouter(prefix="/index", tags=["index"])


@router.get(
    "/users",
    response_model=List[UserResponse],
    summary="List users"
)
async def list_users(
    identifier: Optional[str] = Query(None, description="Filter by user identifier"),
    db: AsyncSession = Depends(get_db)
) -> List[UserResponse]:
    """
    List all users with optional filtering.
    
    Query parameters:
    - identifier: Filter users by identifier
    """
    filters = UserFilter(identifier=identifier) if identifier else None
    use_case = IndexUseCase(db)
    return await use_case.list_users(filters)


@router.get(
    "/conversations",
    response_model=List[ConversationResponse],
    summary="List conversations"
)
async def list_conversations(
    user_id: Optional[UUID] = Query(None, description="Filter by user ID"),
    identifier: Optional[str] = Query(None, description="Filter by user identifier"),
    db: AsyncSession = Depends(get_db)
) -> List[ConversationResponse]:
    """
    List all conversations with optional filtering.
    
    Query parameters:
    - user_id: Filter conversations by user ID
    - identifier: Filter conversations by user identifier
    """
    filters = ConversationFilter(
        user_id=user_id,
        identifier=identifier
    ) if (user_id or identifier) else None
    
    use_case = IndexUseCase(db)
    return await use_case.list_conversations(filters)
