from fastapi import APIRouter, Depends, HTTPException, status, Query, BackgroundTasks
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List, Optional, AsyncGenerator
from uuid import UUID
import json
import asyncio
from datetime import datetime, timezone

from app.database import get_db, AsyncSessionLocal
from app.use_cases.message_use_case import MessageUseCase
from app.schemas.message import MessageCreate, MessageResponse, MessageFilter
from app.repositories.message_repository import MessageRepository
from app.services.auto_response_service import AutoResponseService

router = APIRouter(prefix="/messages", tags=["messages"])


@router.post(
    "/",
    response_model=MessageResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a message"
)
async def create_message(
    message_data: MessageCreate,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db)
) -> MessageResponse:
    """
    Create a new message in a conversation.
    
    Requires:
    - conversation_id: UUID of an existing conversation
    - message: Message content (optional when type is 'tool_call')
    - role: Message role (e.g., "user", "assistant", "system")
    - type: Message type (text, rich_text, tool_call, html)
    
    If the message is from a user, an automatic response will be generated.
    """
    try:
        use_case = MessageUseCase(db)
        created_message = await use_case.create_message(message_data)
        
        # If message is from a user, generate automatic response in background
        if message_data.role == "user":
            background_tasks.add_task(
                _send_auto_response,
                created_message.id,
                message_data.conversation_id
            )
        
        return created_message
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error creating message: {str(e)}"
        )


async def _send_auto_response(
    message_id: UUID,
    conversation_id: UUID
):
    """
    Background task to send automatic response to a user message.
    Uses a new session to avoid session conflicts.
    """
    try:
        # Add a small delay to simulate processing time
        await asyncio.sleep(0.5)
        
        # Create a new session for the background task
        async with AsyncSessionLocal() as new_session:
            auto_response_service = AutoResponseService(new_session)
            response = await auto_response_service.process_and_respond(
                message_id,
                conversation_id
            )
            if response:
                print(f"Auto-response sent: {response.id} for message {message_id}")
    except Exception as e:
        print(f"Error sending auto-response: {e}")
        import traceback
        traceback.print_exc()


@router.get(
    "/",
    response_model=List[MessageResponse],
    summary="List messages"
)
async def list_messages(
    conversation_id: Optional[UUID] = Query(None, description="Filter by conversation ID"),
    db: AsyncSession = Depends(get_db)
) -> List[MessageResponse]:
    """
    List all messages with optional filtering.
    
    Query parameters:
    - conversation_id: Filter messages by conversation ID
    """
    filters = MessageFilter(conversation_id=conversation_id) if conversation_id else None
    use_case = MessageUseCase(db)
    return await use_case.list_messages(filters)


@router.get(
    "/stream",
    summary="Stream messages via Server-Sent Events (SSE)"
)
async def stream_messages(
    conversation_id: Optional[UUID] = Query(None, description="Filter by conversation ID"),
    last_event_id: Optional[str] = Query(None, description="Last message ID received (for reconnection)")
):
    """
    Stream new messages in real-time using Server-Sent Events (SSE).
    
    Query parameters:
    - conversation_id: Filter messages by conversation ID (optional)
    - last_event_id: Last message ID received (for reconnection support)
    
    The stream will send new messages as they are created. Messages are sent
    as JSON objects in the SSE format.
    
    Example client usage (JavaScript):
    ```javascript
    const eventSource = new EventSource('/api/v1/messages/stream?conversation_id=uuid');
    eventSource.onmessage = (event) => {
        const message = JSON.parse(event.data);
        console.log('New message:', message);
    };
    ```
    """
    async def event_generator() -> AsyncGenerator[str, None]:
        """Generate SSE events for new messages"""
        # Create a new database session for this stream
        async with AsyncSessionLocal() as session:
            repository = MessageRepository(session)
            
            # Determine starting timestamp
            start_timestamp = datetime.now(timezone.utc)
            
            # If last_event_id is provided, try to get that message's timestamp
            if last_event_id:
                try:
                    message_id = UUID(last_event_id)
                    last_message = await repository.get_by_id(message_id)
                    if last_message:
                        start_timestamp = last_message.created_at
                except (ValueError, TypeError):
                    # Invalid UUID, use current time
                    pass
            
            # Send initial connection event
            yield f"data: {json.dumps({'type': 'connected', 'timestamp': start_timestamp.isoformat()})}\n\n"
            
            # Poll for new messages
            last_check = start_timestamp
            heartbeat_counter = 0
            while True:
                try:
                    # Get messages created after last check
                    new_messages = await repository.get_messages_after(
                        last_check,
                        conversation_id
                    )
                    
                    # Send each new message as an SSE event
                    for message in new_messages:
                        message_response = MessageResponse.model_validate(message)
                        # Use model_dump with mode='json' to properly serialize UUIDs and datetimes
                        event_data = {
                            'type': 'message',
                            'data': message_response.model_dump(mode='json')
                        }
                        yield f"id: {str(message.id)}\n"
                        yield f"data: {json.dumps(event_data, default=str)}\n\n"
                        
                        # Update last_check to this message's timestamp (add 1 microsecond to avoid duplicates)
                        from datetime import timedelta
                        last_check = message.created_at + timedelta(microseconds=1)
                        print(f"SSE: Sent message {message.id} (role: {message.role}) to stream")
                    
                    # Send heartbeat every 30 seconds to keep connection alive
                    heartbeat_counter += 1
                    if heartbeat_counter >= 60:  # 60 * 0.5 = 30 seconds
                        yield f": heartbeat\n\n"
                        heartbeat_counter = 0
                    
                    # Wait before next poll (poll every 0.5 seconds for faster updates)
                    await asyncio.sleep(0.5)
                    
                except asyncio.CancelledError:
                    # Client disconnected
                    break
                except Exception as e:
                    # Send error event
                    error_data = {
                        'type': 'error',
                        'message': str(e)
                    }
                    yield f"data: {json.dumps(error_data)}\n\n"
                    # Wait a bit before retrying
                    await asyncio.sleep(5)
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable buffering in nginx
        }
    )
