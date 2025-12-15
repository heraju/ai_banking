# API cURL Examples

## Base URL
Assuming the API is running on `http://localhost:8000`

## 1. Create a User

### Create user with identifier
```bash
curl -X POST "http://localhost:8000/api/v1/users/" \
  -H "Content-Type: application/json" \
  -d '{
    "identifier": "user123@example.com"
  }'
```

### Create user without identifier
```bash
curl -X POST "http://localhost:8000/api/v1/users/" \
  -H "Content-Type: application/json" \
  -d '{}'
```

**Response:**
```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "identifier": "user123@example.com",
  "created_at": "2024-01-15T10:30:00Z",
  "updated_at": "2024-01-15T10:30:00Z"
}
```

## 2. Create a Conversation

### Create conversation with user identifier (creates user if not exists)
```bash
curl -X POST "http://localhost:8000/api/v1/conversations/" \
  -H "Content-Type: application/json" \
  -d '{
    "identifier": "user123@example.com",
    "metadata": {
      "source": "web",
      "priority": "high"
    }
  }'
```

### Create conversation with existing user_id
```bash
curl -X POST "http://localhost:8000/api/v1/conversations/" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "550e8400-e29b-41d4-a716-446655440000",
    "metadata": {
      "department": "support",
      "category": "technical"
    }
  }'
```

### Create conversation without user_id or identifier (creates anonymous user)
```bash
curl -X POST "http://localhost:8000/api/v1/conversations/" \
  -H "Content-Type: application/json" \
  -d '{
    "metadata": {
      "source": "api"
    }
  }'
```

**Response:**
```json
{
  "id": "660e8400-e29b-41d4-a716-446655440001",
  "user_id": "550e8400-e29b-41d4-a716-446655440000",
  "metadata": {
    "source": "web",
    "priority": "high"
  },
  "created_at": "2024-01-15T10:35:00Z",
  "updated_at": "2024-01-15T10:35:00Z"
}
```

## 3. List Users

### List all users
```bash
curl -X GET "http://localhost:8000/api/v1/index/users"
```

### List users filtered by identifier
```bash
curl -X GET "http://localhost:8000/api/v1/index/users?identifier=user123@example.com"
```

## 4. List Conversations

### List all conversations
```bash
curl -X GET "http://localhost:8000/api/v1/index/conversations"
```

### List conversations filtered by user_id
```bash
curl -X GET "http://localhost:8000/api/v1/index/conversations?user_id=550e8400-e29b-41d4-a716-446655440000"
```

### List conversations filtered by user identifier
```bash
curl -X GET "http://localhost:8000/api/v1/index/conversations?identifier=user123@example.com"
```

## Complete Workflow Example

### Step 1: Create a user
```bash
USER_RESPONSE=$(curl -s -X POST "http://localhost:8000/api/v1/users/" \
  -H "Content-Type: application/json" \
  -d '{
    "identifier": "john.doe@example.com"
  }')

echo "User created: $USER_RESPONSE"
```

### Step 2: Extract user_id (using jq if available)
```bash
USER_ID=$(echo $USER_RESPONSE | jq -r '.id')
echo "User ID: $USER_ID"
```

### Step 3: Create a conversation for that user
```bash
curl -X POST "http://localhost:8000/api/v1/conversations/" \
  -H "Content-Type: application/json" \
  -d "{
    \"user_id\": \"$USER_ID\",
    \"metadata\": {
      \"source\": \"api\",
      \"initial\": true
    }
  }"
```

## Alternative: Create conversation directly with identifier (user auto-created)
```bash
curl -X POST "http://localhost:8000/api/v1/conversations/" \
  -H "Content-Type: application/json" \
  -d '{
    "identifier": "jane.smith@example.com",
    "metadata": {
      "auto_created_user": true
    }
  }'
```

## 5. Create a Message

### Create text message (default type)
```bash
curl -X POST "http://localhost:8000/api/v1/messages/" \
  -H "Content-Type: application/json" \
  -d '{
    "conversation_id": "660e8400-e29b-41d4-a716-446655440001",
    "message": "Hello, I need help with my account",
    "role": "user",
    "type": "text"
  }'
```

### Create rich_text message
```bash
curl -X POST "http://localhost:8000/api/v1/messages/" \
  -H "Content-Type: application/json" \
  -d '{
    "conversation_id": "660e8400-e29b-41d4-a716-446655440001",
    "message": "Here is some **bold** and *italic* text",
    "role": "assistant",
    "type": "rich_text"
  }'
```

### Create HTML message
```bash
curl -X POST "http://localhost:8000/api/v1/messages/" \
  -H "Content-Type: application/json" \
  -d '{
    "conversation_id": "660e8400-e29b-41d4-a716-446655440001",
    "message": "<div><h1>Welcome</h1><p>This is HTML content</p></div>",
    "role": "assistant",
    "type": "html"
  }'
```

### Create tool_call message (message is optional)
```bash
# Tool call with message
curl -X POST "http://localhost:8000/api/v1/messages/" \
  -H "Content-Type: application/json" \
  -d '{
    "conversation_id": "660e8400-e29b-41d4-a716-446655440001",
    "message": "Calling transfer_money function",
    "role": "assistant",
    "type": "tool_call",
    "tool_descriptor": {
      "function_name": "transfer_money",
      "parameters": {
        "amount": 100.50,
        "recipient": "john.doe@example.com"
      },
      "tool_call_id": "call_abc123"
    }
  }'

# Tool call without message (message is optional when type is tool_call)
curl -X POST "http://localhost:8000/api/v1/messages/" \
  -H "Content-Type: application/json" \
  -d '{
    "conversation_id": "660e8400-e29b-41d4-a716-446655440001",
    "role": "assistant",
    "type": "tool_call",
    "tool_descriptor": {
      "function_name": "transfer_money",
      "parameters": {
        "amount": 100.50,
        "recipient": "john.doe@example.com"
      },
      "tool_call_id": "call_abc123"
    }
  }'
```

**Response:**
```json
{
  "id": "770e8400-e29b-41d4-a716-446655440002",
  "conversation_id": "660e8400-e29b-41d4-a716-446655440001",
  "message": "Hello, I need help with my account",
  "role": "user",
  "type": "text",
  "tool_descriptor": null,
  "created_at": "2024-01-15T10:40:00Z",
  "updated_at": "2024-01-15T10:40:00Z"
}
```

## 6. List Messages

### List all messages
```bash
curl -X GET "http://localhost:8000/api/v1/messages/"
```

### List messages for a specific conversation
```bash
curl -X GET "http://localhost:8000/api/v1/messages/?conversation_id=660e8400-e29b-41d4-a716-446655440001"
```

## 7. Stream Messages (Server-Sent Events)

### Stream all messages
```bash
curl -N "http://localhost:8000/api/v1/messages/stream"
```

### Stream messages for a specific conversation
```bash
curl -N "http://localhost:8000/api/v1/messages/stream?conversation_id=660e8400-e29b-41d4-a716-446655440001"
```

### Stream with reconnection support (last_event_id)
```bash
curl -N "http://localhost:8000/api/v1/messages/stream?conversation_id=660e8400-e29b-41d4-a716-446655440001&last_event_id=770e8400-e29b-41d4-a716-446655440002"
```

**Note:** The `-N` flag disables buffering for real-time streaming.

**SSE Event Format:**
```
id: <message-uuid>
data: {"type": "message", "data": {...message object...}}

: heartbeat

data: {"type": "connected", "timestamp": "2024-01-15T10:40:00Z"}
```

**JavaScript Client Example:**
```javascript
const eventSource = new EventSource(
  'http://localhost:8000/api/v1/messages/stream?conversation_id=YOUR_CONVERSATION_ID'
);

eventSource.onmessage = (event) => {
  const data = JSON.parse(event.data);
  if (data.type === 'message') {
    console.log('New message:', data.data);
  }
};

eventSource.onerror = (error) => {
  console.error('SSE error:', error);
  eventSource.close();
};
```

## Complete Workflow Example with Messages

### Step 1: Create a user
```bash
USER_RESPONSE=$(curl -s -X POST "http://localhost:8000/api/v1/users/" \
  -H "Content-Type: application/json" \
  -d '{
    "identifier": "john.doe@example.com"
  }')
```

### Step 2: Extract user_id
```bash
USER_ID=$(echo $USER_RESPONSE | jq -r '.id')
```

### Step 3: Create a conversation
```bash
CONV_RESPONSE=$(curl -s -X POST "http://localhost:8000/api/v1/conversations/" \
  -H "Content-Type: application/json" \
  -d "{
    \"user_id\": \"$USER_ID\",
    \"metadata\": {
      \"source\": \"api\"
    }
  }")
```

### Step 4: Extract conversation_id
```bash
CONV_ID=$(echo $CONV_RESPONSE | jq -r '.id')
```

### Step 5: Create messages in the conversation
```bash
# User message (text type)
curl -X POST "http://localhost:8000/api/v1/messages/" \
  -H "Content-Type: application/json" \
  -d "{
    \"conversation_id\": \"$CONV_ID\",
    \"message\": \"Hello, I need help\",
    \"role\": \"user\",
    \"type\": \"text\"
  }"

# Assistant message (text type)
curl -X POST "http://localhost:8000/api/v1/messages/" \
  -H "Content-Type: application/json" \
  -d "{
    \"conversation_id\": \"$CONV_ID\",
    \"message\": \"How can I help you today?\",
    \"role\": \"assistant\",
    \"type\": \"text\"
  }"

# Tool call message (message is optional)
curl -X POST "http://localhost:8000/api/v1/messages/" \
  -H "Content-Type: application/json" \
  -d "{
    \"conversation_id\": \"$CONV_ID\",
    \"role\": \"assistant\",
    \"type\": \"tool_call\",
    \"tool_descriptor\": {
      \"function_name\": \"transfer_money\",
      \"parameters\": {
        \"amount\": 50.00,
        \"recipient\": \"jane@example.com\"
      }
    }
  }"
```

### Step 6: List all messages in the conversation
```bash
curl -X GET "http://localhost:8000/api/v1/messages/?conversation_id=$CONV_ID" | jq
```

## Pretty Print JSON Responses

Add `| jq` to any curl command for formatted output:
```bash
curl -X GET "http://localhost:8000/api/v1/index/users" | jq
```

## Health Check
```bash
curl -X GET "http://localhost:8000/health"
```

## API Documentation
Visit `http://localhost:8000/docs` in your browser for interactive API documentation.
