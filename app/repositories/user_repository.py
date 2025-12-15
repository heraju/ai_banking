from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import selectinload
from typing import Optional, List
from uuid import UUID

from app.models.user import User
from app.schemas.user import UserCreate, UserFilter


class UserRepository:
    """Repository for user operations"""
    
    def __init__(self, session: AsyncSession):
        self.session = session
    
    async def create(self, user_data: UserCreate) -> User:
        """Create a new user"""
        user = User(**user_data.model_dump())
        self.session.add(user)
        try:
            await self.session.commit()
            await self.session.refresh(user)
            return user
        except IntegrityError as e:
            await self.session.rollback()
            # Check if it's a unique constraint violation on identifier
            if "uq_users_identifier" in str(e.orig) or "identifier" in str(e.orig).lower():
                raise ValueError(f"User with identifier '{user_data.identifier}' already exists")
            raise
    
    async def get_by_id(self, user_id: UUID) -> Optional[User]:
        """Get user by ID"""
        result = await self.session.execute(
            select(User).where(User.id == user_id)
        )
        return result.scalar_one_or_none()
    
    async def get_by_identifier(self, identifier: str) -> Optional[User]:
        """Get user by identifier"""
        result = await self.session.execute(
            select(User).where(User.identifier == identifier)
        )
        return result.scalar_one_or_none()
    
    async def get_or_create_by_identifier(self, identifier: Optional[str]) -> User:
        """Get user by identifier or create if not exists"""
        if identifier is None:
            # Create user without identifier
            user = User()
            self.session.add(user)
            await self.session.commit()
            await self.session.refresh(user)
            return user
        
        user = await self.get_by_identifier(identifier)
        if user is None:
            user = User(identifier=identifier)
            self.session.add(user)
            try:
                await self.session.commit()
                await self.session.refresh(user)
            except IntegrityError as e:
                await self.session.rollback()
                # If user was created by another process, fetch it
                user = await self.get_by_identifier(identifier)
                if user is None:
                    # Check if it's a unique constraint violation
                    if "uq_users_identifier" in str(e.orig) or "identifier" in str(e.orig).lower():
                        raise ValueError(f"User with identifier '{identifier}' already exists")
                    raise
        return user
    
    async def list(self, filters: Optional[UserFilter] = None) -> List[User]:
        """List users with optional filters"""
        query = select(User)
        
        if filters:
            if filters.identifier:
                query = query.where(User.identifier == filters.identifier)
        
        result = await self.session.execute(query)
        return list(result.scalars().all())
