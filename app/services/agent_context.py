"""
Context manager for agent tool execution.
Allows tools to access conversation context (e.g., conversation_id, auto_response_service) during execution.
"""
import threading
from typing import Optional, Any, Dict
from uuid import UUID
import queue
import time

# Thread-local storage for agent context
_context = threading.local()


class AgentContext:
    """Context manager for agent execution context"""
    
    def __init__(self, conversation_id: UUID, auto_response_service: Any = None, event_loop: Any = None):
        self.conversation_id = conversation_id
        self.auto_response_service = auto_response_service
        self.event_loop = event_loop
        self._previous_context = None
        self._previous_service = None
        self._previous_loop = None
    
    def __enter__(self):
        """Set the context for this thread"""
        self._previous_context = getattr(_context, 'conversation_id', None)
        self._previous_service = getattr(_context, 'auto_response_service', None)
        self._previous_loop = getattr(_context, 'event_loop', None)
        _context.conversation_id = self.conversation_id
        _context.auto_response_service = self.auto_response_service
        _context.event_loop = self.event_loop
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Restore previous context"""
        if self._previous_context is not None:
            _context.conversation_id = self._previous_context
        else:
            if hasattr(_context, 'conversation_id'):
                delattr(_context, 'conversation_id')
        
        if self._previous_service is not None:
            _context.auto_response_service = self._previous_service
        else:
            if hasattr(_context, 'auto_response_service'):
                delattr(_context, 'auto_response_service')
        
        if self._previous_loop is not None:
            _context.event_loop = self._previous_loop
        else:
            if hasattr(_context, 'event_loop'):
                delattr(_context, 'event_loop')
        return False


def get_conversation_id() -> Optional[UUID]:
    """Get the current conversation ID from thread-local context"""
    return getattr(_context, 'conversation_id', None)


def get_auto_response_service() -> Optional[Any]:
    """Get the current auto response service from thread-local context"""
    return getattr(_context, 'auto_response_service', None)


def get_event_loop() -> Optional[Any]:
    """Get the current event loop from thread-local context"""
    return getattr(_context, 'event_loop', None)


# Global queue for tool call requests from sync context
_tool_call_queue: Dict[str, queue.Queue] = {}

# Cache for tool call results (keyed by query/parameters)
_tool_call_cache: Dict[str, Any] = {}


def create_tool_call_request(function_name: str, parameters: Dict[str, Any]) -> str:
    """Create a tool call request and return request_id. Returns immediately."""
    import uuid
    request_id = str(uuid.uuid4())
    _tool_call_queue[request_id] = queue.Queue()
    
    # Store the request in context for async handler to pick up
    if not hasattr(_context, 'pending_tool_calls'):
        _context.pending_tool_calls = []
    _context.pending_tool_calls.append({
        'request_id': request_id,
        'function_name': function_name,
        'parameters': parameters
    })
    
    return request_id


def wait_for_tool_call_result(request_id: str, timeout: float = 30.0) -> Optional[Any]:
    """Wait for tool call result. Called from sync context."""
    if request_id not in _tool_call_queue:
        return None
    
    try:
        result = _tool_call_queue[request_id].get(timeout=timeout)
        return result
    except queue.Empty:
        return None
    finally:
        # Cleanup
        if request_id in _tool_call_queue:
            del _tool_call_queue[request_id]


def set_tool_call_result(request_id: str, result: Any):
    """Set tool call result. Called from async context."""
    if request_id in _tool_call_queue:
        _tool_call_queue[request_id].put(result)


def get_tool_call_result(query: str) -> Optional[Any]:
    """Get cached tool call result. Called from sync context."""
    return _tool_call_cache.get(query)


def cache_tool_call_result(query: str, result: Any):
    """Cache tool call result. Called from sync context."""
    _tool_call_cache[query] = result


def get_pending_tool_calls() -> list:
    """Get pending tool calls from context. Called from async context."""
    if hasattr(_context, 'pending_tool_calls'):
        calls = _context.pending_tool_calls.copy()  # Return copy, don't clear yet
        return calls
    return []


def clear_pending_tool_calls():
    """Clear pending tool calls. Called from async context."""
    if hasattr(_context, 'pending_tool_calls'):
        _context.pending_tool_calls = []
