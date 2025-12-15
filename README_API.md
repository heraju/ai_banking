# AI Banking API

FastAPI application for managing users and conversations with a clean architecture.

## Project Structure

```
app/
├── api/              # API routes
│   └── v1/          # API version 1
├── config.py        # Application configuration
├── database.py      # Database connection and session management
├── main.py          # FastAPI application entry point
├── models/          # SQLAlchemy models
├── repositories/    # Data access layer
├── schemas/         # Pydantic schemas for request/response validation
└── use_cases/       # Business logic layer

migrations/          # Alembic database migrations
```

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment:**
   ```bash
   cp .env.example .env
   # Edit .env with your database credentials
   ```

3. **Run migrations:**
   
   **If using uv:**
   ```bash
   uv run alembic upgrade head
   ```
   
   **If using conda/pip directly:**
   ```bash
   alembic upgrade head
   ```
   
   **Note:** Make sure your `.env` file has the correct `DATABASE_URL` configured before running migrations.

4. **Start the server:**
   ```bash
   uvicorn app.main:app --reload
   ```

## API Endpoints

### Create Conversation
- **POST** `/api/v1/conversations/`
- Accepts either `user_id` (UUID) or `identifier` (string) to create/find user
- Creates a new conversation for the user

**Request Body:**
```json
{
  "user_id": "optional-uuid",
  "identifier": "optional-user-identifier",
  "metadata": {}
}
```

### Index Users
- **GET** `/api/v1/index/users`
- Query parameters:
  - `identifier` (optional): Filter by user identifier

### Index Conversations
- **GET** `/api/v1/index/conversations`
- Query parameters:
  - `user_id` (optional): Filter by user ID
  - `identifier` (optional): Filter by user identifier

### Create Message
- **POST** `/api/v1/messages/`
- Creates a new message in a conversation

**Request Body:**
```json
{
  "conversation_id": "uuid-of-conversation",
  "message": "Message content",
  "role": "user",
  "type": "text",
  "tool_descriptor": null
}
```

**Message Types:**
- `text` (default) - Plain text message
- `rich_text` - Rich text with formatting (markdown)
- `tool_call` - Tool/function call message
- `html` - HTML formatted message

**Field Notes:**
- `message` - Required for all types except `tool_call` (optional when type is `tool_call`)
- `tool_descriptor` (optional, JSON) - Used when `type` is `tool_call`, contains tool/function call information (function name, parameters, etc.)

### List Messages
- **GET** `/api/v1/messages/`
- Query parameters:
  - `conversation_id` (optional): Filter messages by conversation ID

### Stream Messages (Server-Sent Events)
- **GET** `/api/v1/messages/stream`
- Streams new messages in real-time using Server-Sent Events (SSE)
- Query parameters:
  - `conversation_id` (optional): Filter messages by conversation ID
  - `last_event_id` (optional): Last message ID received (for reconnection support)
- Returns: `text/event-stream` with SSE formatted events
- Events include:
  - `connected`: Initial connection event
  - `message`: New message event
  - `heartbeat`: Keep-alive ping
  - `error`: Error event

**Example JavaScript Client:**
```javascript
const eventSource = new EventSource('/api/v1/messages/stream?conversation_id=uuid');
eventSource.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.type === 'message') {
        console.log('New message:', data.data);
    }
};
```

## Web Chat Interface

A simple HTML/JavaScript chat interface is available at `chat.html`. To use it:

1. Start the API server: `uvicorn app.main:app --reload`
2. Open `chat.html` in your web browser
3. Set your user identifier (email)
4. Create a new conversation or load an existing one
5. Start chatting!

The chat interface includes:
- Real-time message streaming via SSE
- User management
- Conversation management
- Message history
- Support for all message types (text, rich_text, tool_call, html)

## API Documentation

Once the server is running, visit:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Database Migrations

### Apply Migrations

**Apply all pending migrations:**
```bash
# Using uv
uv run alembic upgrade head

# Using conda/pip directly
alembic upgrade head
```

**Apply migrations up to a specific revision:**
```bash
uv run alembic upgrade <revision_id>
```

**Check current migration status:**
```bash
uv run alembic current
```

**View migration history:**
```bash
uv run alembic history
```

### Create New Migrations

**Auto-generate migration from model changes:**
```bash
uv run alembic revision --autogenerate -m "description of changes"
```

**Create empty migration file:**
```bash
uv run alembic revision -m "description of changes"
```

### Rollback Migrations

**Rollback one migration:**
```bash
uv run alembic downgrade -1
```

**Rollback to a specific revision:**
```bash
uv run alembic downgrade <revision_id>
```

**Rollback all migrations:**
```bash
uv run alembic downgrade base
```

### Important Notes

1. **Before running migrations:**
   - Ensure your `.env` file has the correct `DATABASE_URL`
   - Make sure the database exists (PostgreSQL must be running)
   - Verify you have the `greenlet` package installed (required for async SQLAlchemy)

2. **Current migration:**
   - The initial migration creates the `users` and `conversations` tables
   - The `identifier` field in `users` table has a unique constraint

3. **Troubleshooting:**
   - If you get "greenlet library is required" error, install it: `uv pip install greenlet` or `pip install greenlet`
   - If migrations fail, check your database connection string in `.env`
