from fastapi import APIRouter

from app.api.v1 import conversations
from app.api.v1 import index
from app.api.v1 import users
from app.api.v1 import messages

api_router = APIRouter()

api_router.include_router(users.router)
api_router.include_router(conversations.router)
api_router.include_router(messages.router)
api_router.include_router(index.router)
