import dspy
import json
import logging
import time
import hashlib
import asyncio
from typing import List, Dict, Any, Callable, Optional
from uuid import UUID

logger = logging.getLogger(__name__)

# Import custom ClientReAct agent
try:
    from .client_react_agent import ClientReAct, ClientToolPendingException
except ImportError:
    from agents.client_react_agent import ClientReAct, ClientToolPendingException

# Import MLflow tracking
try:
    from app.services.mlflow_tracker import (
        log_llm_prompt, log_llm_response, log_tool_call, 
        log_agent_run, is_mlflow_enabled
    )
    _mlflow_available = True
except ImportError:
    _mlflow_available = False
    def log_llm_prompt(*args, **kwargs): pass
    def log_llm_response(*args, **kwargs): pass
    def log_tool_call(*args, **kwargs): pass
    def log_agent_run(*args, **kwargs): pass
    def is_mlflow_enabled(): return False

# Configure DSPy LM
try:
    lm = dspy.LM('bedrock/us.amazon.nova-pro-v1:0')
    dspy.configure(lm=lm)
    _lm_configured = True
    logger.info("DSPy LM configured successfully")
except Exception as e:
    logger.warning(f"Could not configure DSPy LM: {e}")
    _lm_configured = False
    lm = None

# Track pending client tool calls: {conversation_id: {function_name: {params_hash: tool_call_id}}}
_pending_client_tool_calls: Dict[str, Dict[str, Dict[str, str]]] = {}


def clear_pending_tool_call(conversation_id: UUID, function_name: str, parameters: Dict[str, Any]):
    """Clear a pending client tool call from tracking."""
    if not conversation_id:
        return
    
    conv_id_str = str(conversation_id)
    params_str = f"{function_name}:{json.dumps(parameters, sort_keys=True)}"
    params_hash = hashlib.md5(params_str.encode()).hexdigest()
    
    if conv_id_str in _pending_client_tool_calls:
        if function_name in _pending_client_tool_calls[conv_id_str]:
            if params_hash in _pending_client_tool_calls[conv_id_str][function_name]:
                del _pending_client_tool_calls[conv_id_str][function_name][params_hash]
                # Clean up empty dicts
                if not _pending_client_tool_calls[conv_id_str][function_name]:
                    del _pending_client_tool_calls[conv_id_str][function_name]
                if not _pending_client_tool_calls[conv_id_str]:
                    del _pending_client_tool_calls[conv_id_str]


def _send_client_tool_call(
    conversation_id: UUID,
    service: Any,
    loop: Any,
    function_name: str,
    parameters: Dict[str, Any],
    params_hash: str
) -> str:
    """Send tool_call message to client and track it."""
    from app.services.agent_context import get_conversation_id
    
    conv_id_str = str(conversation_id)
    
    # Initialize tracking structure
    if conv_id_str not in _pending_client_tool_calls:
        _pending_client_tool_calls[conv_id_str] = {}
    if function_name not in _pending_client_tool_calls[conv_id_str]:
        _pending_client_tool_calls[conv_id_str][function_name] = {}
    
    # Check for duplicate call
    if params_hash in _pending_client_tool_calls[conv_id_str][function_name]:
        existing_id = _pending_client_tool_calls[conv_id_str][function_name][params_hash]
        logger.warning(f"Tool call already pending for {function_name} (id: {existing_id})")
        raise ClientToolPendingException(
            tool_call_id=str(existing_id),
            function_name=function_name,
            parameters=parameters
        )
    
    # Send tool_call message
    future = asyncio.run_coroutine_threadsafe(
        service.send_tool_call_message(
            conversation_id=conversation_id,
            function_name=function_name,
            parameters=parameters
        ),
        loop
    )
    
    tool_call_id = future.result(timeout=5.0)
    _pending_client_tool_calls[conv_id_str][function_name][params_hash] = tool_call_id
    
    logger.info(f"Tool call sent for {function_name}, pausing agent")
    raise ClientToolPendingException(
        tool_call_id=str(tool_call_id),
        function_name=function_name,
        parameters=parameters
    )


def search_contact(query: str) -> list:
    """
    Search for contacts by name, account number, or email (client-side tool).
    
    Args:
        query: Search query (supports partial matching)
    
    Returns:
        List of matching contacts, or empty list if no matches.
    """
    from app.services.agent_context import get_conversation_id, get_auto_response_service, get_event_loop
    
    conversation_id = get_conversation_id()
    service = get_auto_response_service()
    loop = get_event_loop()
    
    if not conversation_id or not service or not loop:
        logger.error("Missing context for search_contact")
        return []
    
    if _mlflow_available:
        log_tool_call("search_contact", {"query": query}, str(conversation_id))
    
    params_hash = hashlib.md5(f"search_contact:{query}".encode()).hexdigest()
    _send_client_tool_call(conversation_id, service, loop, "search_contact", {"query": query}, params_hash)


def initiate_transfer(recipient_name: str, amount: float, account_number: str = None, description: str = "") -> str:
    """
    Initiate a money transfer to a recipient (client-side tool).
    
    Args:
        recipient_name: Name of the recipient
        amount: Transfer amount (must be positive)
        account_number: Optional account number
        description: Optional transfer description
    
    Returns:
        Transfer confirmation dictionary with status, transfer_id, etc.
    """
    from app.services.agent_context import get_conversation_id, get_auto_response_service, get_event_loop
    
    conversation_id = get_conversation_id()
    service = get_auto_response_service()
    loop = get_event_loop()
    
    if not conversation_id or not service or not loop:
        logger.error("Missing context for initiate_transfer")
        raise ClientToolPendingException(
            tool_call_id="missing_context",
            function_name="initiate_transfer",
            parameters={"recipient_name": recipient_name, "amount": amount, "account_number": account_number, "description": description}
        )
    
    if amount <= 0:
        raise ClientToolPendingException(
            tool_call_id="invalid_amount",
            function_name="initiate_transfer",
            parameters={"recipient_name": recipient_name, "amount": amount, "account_number": account_number, "description": description}
        )
    
    if _mlflow_available:
        log_tool_call("initiate_transfer", {
            "recipient_name": recipient_name,
            "amount": amount,
            "account_number": account_number,
            "description": description
        }, str(conversation_id))
    
    params_hash = hashlib.md5(
        f"initiate_transfer:{recipient_name}:{amount}:{account_number or ''}:{description or ''}".encode()
    ).hexdigest()
    
    _send_client_tool_call(
        conversation_id, service, loop, "initiate_transfer",
        {"recipient_name": recipient_name, "amount": amount, "account_number": account_number, "description": description},
        params_hash
    )


def _generate_tool_descriptions(tools: List[Callable]) -> str:
    """Generate tool descriptions for system prompt."""
    import inspect
    
    descriptions = []
    for tool in tools:
        sig = inspect.signature(tool)
        docstring = tool.__doc__ or ""
        
        # Extract parameters
        params = []
        for param_name, param in sig.parameters.items():
            param_type = param.annotation if param.annotation != inspect.Parameter.empty else "Any"
            param_default = f" (default: {param.default})" if param.default != inspect.Parameter.empty else ""
            params.append(f"{param_name}: {param_type}{param_default}")
        
        # Format description
        tool_desc = f"**{tool.__name__}**\n"
        tool_desc += f"  {docstring.split(chr(10))[0] if docstring else 'No description'}\n"
        tool_desc += f"  Parameters: {', '.join(params)}\n"
        descriptions.append(tool_desc)
    
    return "\n\n".join(descriptions)


def _create_system_prompt() -> str:
    """Create system prompt with tool descriptions."""
    tool_descriptions = _generate_tool_descriptions([search_contact, initiate_transfer])
    
    return f"""You are a helpful assistant for managing contacts and processing transactions.

AVAILABLE CLIENT TOOLS:

{tool_descriptions}

IMPORTANT NOTES:
- Always use search_contact first to find the recipient before initiating a transfer
- The search_contact tool supports partial name matching
- The initiate_transfer tool requires a positive amount
- When a tool is called, wait for the results before proceeding
- Provide clear, helpful responses based on tool results"""


_system_prompt = _create_system_prompt()


class MoneyTransferAssistant(dspy.Signature):
    """{_system_prompt}"""
    question: str = dspy.InputField(desc="User's question about contacts or transactions")
    answer: str = dspy.OutputField(desc="Final answer after using tools")


# Initialize agent
react_agent = None
if _lm_configured:
    try:
        react_agent = ClientReAct(
            MoneyTransferAssistant,
            client_tools=[search_contact, initiate_transfer],
            tools=[]
        )
        logger.info("ClientReAct agent created successfully")
    except Exception as e:
        logger.error(f"Could not create ClientReAct agent: {e}", exc_info=True)


def transfer_money(question: str, conversation_id: Optional[UUID] = None) -> Optional[str]:
    """
    Main function to handle money transfer questions using the ReAct agent.
    
    Args:
        question: Natural language question about money transfer
        conversation_id: Optional conversation ID for MLflow tracking
    
    Returns:
        Answer from the ReAct agent, or None if client tool pending, or error message
    """
    if not _lm_configured or react_agent is None:
        error_msg = "I'm sorry, the AI agent is not currently available. Please try again later."
        if _mlflow_available:
            log_agent_run(conversation_id, question, error=error_msg, status="agent_not_available")
        return error_msg
    
    start_time = time.time()
    
    # Log system prompt
    if _mlflow_available and is_mlflow_enabled():
        log_llm_prompt(_system_prompt, role="system")
    
    try:
        result = react_agent(question=question)
        
        # Client tool pending
        if result is None:
            if _mlflow_available:
                log_agent_run(conversation_id, question, status="client_tool_pending")
            return None
        
        # Extract answer
        answer = result.answer if hasattr(result, 'answer') else str(result)
        latency = time.time() - start_time
        
        # Log response
        if _mlflow_available:
            log_llm_response(answer, model="bedrock/us.amazon.nova-pro-v1:0", conversation_id=str(conversation_id) if conversation_id else None)
            log_agent_run(conversation_id, question, answer=answer, latency_seconds=latency)
        
        logger.info(f"Agent response generated (latency: {latency:.2f}s)")
        return answer
        
    except ClientToolPendingException as e:
        logger.info(f"Client tool pending: {e.function_name}")
        if _mlflow_available:
            log_agent_run(conversation_id, question, status="client_tool_pending", tool_function=e.function_name)
        return None
    except Exception as e:
        logger.error(f"Error in agent execution: {e}", exc_info=True)
        error_msg = f"Error processing request: {str(e)}"
        if _mlflow_available:
            log_agent_run(conversation_id, question, error=error_msg, status="error")
        return error_msg
