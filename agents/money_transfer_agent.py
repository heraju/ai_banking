import dspy
import json
import logging
import time
from typing import List, Dict, Any, Callable, Optional
from uuid import UUID

logger = logging.getLogger(__name__)

# Import custom ClientReAct agent
try:
    from .client_react_agent import ClientReAct, ClientToolPendingException
except ImportError:
    # Fallback for absolute import
    from agents.client_react_agent import ClientReAct, ClientToolPendingException

# Import MLflow tracking
try:
    from app.services.mlflow_tracker import (
        track_llm_call, log_llm_prompt, log_llm_response, 
        log_tool_call, log_agent_run, is_mlflow_enabled
    )
    _mlflow_available = True
    # Try to import MLflow tracing directly - use the same check as mlflow_tracker
    # In MLflow 3.x, use mlflow.trace (not from mlflow.tracing)
    try:
        import mlflow
        mlflow_version = getattr(mlflow, '__version__', 'unknown')
        logger.info(f"MLflow version: {mlflow_version}")
        
        # Check if mlflow.trace exists (MLflow 3.x style)
        if hasattr(mlflow, 'trace'):
            _mlflow_tracing_available = True
            trace = mlflow.trace  # Use as decorator or context manager
            logger.info("Found mlflow.trace - using MLflow 3.x API")
            
            # Try to import SpanKind
            try:
                from mlflow.tracing import SpanKind
            except ImportError:
                try:
                    from mlflow.tracing.span import SpanKind
                except ImportError:
                    # Create a simple enum-like class
                    class SpanKind:
                        LLM = "LLM"
                        TOOL = "TOOL"
                        CHAIN = "CHAIN"
            
            # Try to get update_current_trace
            try:
                from mlflow import update_current_trace
            except ImportError:
                try:
                    from mlflow.tracing import update_current_trace
                except ImportError:
                    update_current_trace = None
            
            logger.info("MLflow tracing imports successful (MLflow 3.x style)")
        else:
            # Try old API (MLflow 2.8-2.x)
            try:
                from mlflow.tracing import trace, SpanKind
                _mlflow_tracing_available = True
                logger.info("Found mlflow.tracing.trace - using MLflow 2.x API")
            except ImportError:
                _mlflow_tracing_available = False
                logger.error("Could not find trace function in MLflow")
    except Exception as e:
        _mlflow_tracing_available = False
        logger.error(f"MLflow tracing not available (error: {e})", exc_info=True)
except ImportError:
    logger.warning("MLflow tracking not available")
    _mlflow_available = False
    _mlflow_tracing_available = False
    # Create no-op functions
    def track_llm_call(*args, **kwargs):
        from contextlib import nullcontext
        return nullcontext()
    def log_llm_prompt(*args, **kwargs): pass
    def log_llm_response(*args, **kwargs): pass
    def log_tool_call(*args, **kwargs): pass
    def log_agent_run(*args, **kwargs): pass
    def is_mlflow_enabled(): return False

# Try to configure LM, but handle errors gracefully
try:
    logger.info("Attempting to configure DSPy LM with Bedrock")
    # Configure LM with additional parameters to help with content filtering
    lm = dspy.LM('bedrock/us.amazon.nova-pro-v1:0')
    dspy.configure(lm=lm)
    _lm_configured = True
    logger.info("DSPy LM configured successfully with Bedrock")
except Exception as e:
    logger.warning(f"Could not configure DSPy LM (Bedrock): {e}")
    logger.warning("Agent will not be available. Install boto3 and configure AWS credentials to use the agent.")
    _lm_configured = False
    lm = None

# Mock contact database for demonstration
CONTACTS_DB = [
    {"name": "John Doe", "account_number": "1234567890", "bank": "Chase", "email": "john.doe@email.com"},
    {"name": "John Doe Jr.", "account_number": "1234567899", "bank": "Chase", "email": "john.doe.jr@email.com"},
    {"name": "Jane Smith", "account_number": "0987654321", "bank": "Bank of America", "email": "jane.smith@email.com"},
    {"name": "Bob Johnson", "account_number": "5555555555", "bank": "Wells Fargo", "email": "bob.johnson@email.com"},
]

# Track pending client tool calls to prevent duplicate calls
# Format: {conversation_id: {function_name: {params_hash: tool_call_id}}}
_pending_client_tool_calls: Dict[str, Dict[str, Dict[str, str]]] = {}


def clear_pending_tool_call(conversation_id: UUID, function_name: str, parameters: Dict[str, Any]):
    """
    Clear a pending client tool call from the tracking dictionary.
    Called when a tool_call response is received from the client.
    
    Args:
        conversation_id: The conversation ID
        function_name: Name of the function that was called
        parameters: Parameters that were passed to the function
    """
    import hashlib
    
    if not conversation_id:
        return
    
    conv_id_str = str(conversation_id)
    
    # Generate params hash
    params_str = f"{function_name}:{json.dumps(parameters, sort_keys=True)}"
    params_hash = hashlib.md5(params_str.encode()).hexdigest()
    
    # Remove from tracking dictionary
    if conv_id_str and conv_id_str in _pending_client_tool_calls:
        if function_name in _pending_client_tool_calls[conv_id_str]:
            if params_hash in _pending_client_tool_calls[conv_id_str][function_name]:
                del _pending_client_tool_calls[conv_id_str][function_name][params_hash]
                logger.debug(f"Cleared pending tool call for {function_name} (params_hash: {params_hash})")
                
                # Clean up empty dictionaries
                if not _pending_client_tool_calls[conv_id_str][function_name]:
                    del _pending_client_tool_calls[conv_id_str][function_name]
                if not _pending_client_tool_calls[conv_id_str]:
                    del _pending_client_tool_calls[conv_id_str]


def search_contact(query: str) -> list:
    """
    Search for contacts by name, account number, or email.
    Supports partial matches and returns all matching contacts.
    
    This function creates a tool_call message and returns immediately.
    The client will execute the search and send results back.
    The agent will be re-invoked when the tool_call response is received.
    
    Args:
        query: Search query (name, account number, or email). Supports partial matching.
               Example: "john" will match "John Doe" and "John Doe Jr."
    
    Returns:
        List of matching contact dictionaries. Each contact contains:
        - name: str - Full name of the contact
        - account_number: str - Account number
        - bank: str - Bank name
        - email: str - Email address (if available)
        Returns empty list [] if no matches found or if query is empty.
    """
    import asyncio
    from app.services.agent_context import get_conversation_id, get_auto_response_service, get_event_loop
    
    logger.info(f"search_contact called with query: {query}")
    
    # Get context
    conversation_id = get_conversation_id()
    service = get_auto_response_service()
    loop = get_event_loop()
    
    if not conversation_id or not service or not loop:
        logger.error(f"Missing context: conversation_id={conversation_id}, service={service is not None}, loop={loop is not None}")
        return []
    
    logger.debug(f"Using conversation_id: {conversation_id}")
    
    # Log tool call to MLflow
    if _mlflow_available:
        log_tool_call(
            function_name="search_contact",
            parameters={"query": query},
            conversation_id=str(conversation_id) if conversation_id else None
        )
    
    # Check if there's already a pending tool call for this query (prevent retries)
    import hashlib
    params_hash = hashlib.md5(f"search_contact:{query}".encode()).hexdigest()
    
    conv_id_str = str(conversation_id) if conversation_id else None
    if conv_id_str not in _pending_client_tool_calls:
        _pending_client_tool_calls[conv_id_str] = {}
    if "search_contact" not in _pending_client_tool_calls[conv_id_str]:
        _pending_client_tool_calls[conv_id_str]["search_contact"] = {}
    
    if params_hash in _pending_client_tool_calls[conv_id_str]["search_contact"]:
        existing_tool_call_id = _pending_client_tool_calls[conv_id_str]["search_contact"][params_hash]
        logger.warning(f"Client tool call already pending for query '{query}' (tool_call_id: {existing_tool_call_id}), preventing retry")
        raise ClientToolPendingException(
            tool_call_id=str(existing_tool_call_id),
            function_name="search_contact",
            parameters={"query": query}
        )
    
    # Send tool_call message asynchronously (non-blocking)
    try:
        # Schedule the async call and wait for tool_call_id
        future = asyncio.run_coroutine_threadsafe(
            service.send_tool_call_message(
                conversation_id=conversation_id,
                function_name="search_contact",
                parameters={"query": query}
            ),
            loop
        )
        
        # Wait for the tool_call_id (this is fast, just DB write)
        tool_call_id = future.result(timeout=5.0)
        
        # Track the pending call (use string key for consistency)
        conv_id_str = str(conversation_id) if conversation_id else None
        if conv_id_str not in _pending_client_tool_calls:
            _pending_client_tool_calls[conv_id_str] = {}
        if "search_contact" not in _pending_client_tool_calls[conv_id_str]:
            _pending_client_tool_calls[conv_id_str]["search_contact"] = {}
        _pending_client_tool_calls[conv_id_str]["search_contact"][params_hash] = tool_call_id
        
        # Raise exception to pause agent execution
        # The agent will be re-invoked when the client responds
        logger.info(f"Tool call message sent for search_contact with query: {query}, raising ClientToolPendingException to pause agent")
        raise ClientToolPendingException(
            tool_call_id=str(tool_call_id),
            function_name="search_contact",
            parameters={"query": query}
        )
            
    except ClientToolPendingException:
        # Re-raise to pause agent
        raise
    except Exception as e:
        logger.error(f"Error sending tool_call message: {e}", exc_info=True)
        # Return empty list as fallback
        return []


def initiate_transfer(recipient_name: str, amount: float, account_number: str = None, description: str = "") -> str:
    """
    Initiate a money transfer to a recipient.
    This is a client-side tool - it sends a tool_call message to the client and pauses agent execution.
    
    Args:
        recipient_name: Name of the recipient (required). Used to search for contact if account_number not provided.
        amount: Transfer amount (required, must be positive number). Example: 100.50
        account_number: Optional account number. If not provided, will search for recipient by name.
        description: Optional transfer description/memo (default: empty string)
    
    Returns:
        Dictionary with transfer confirmation containing:
        - status: str - "success" or "error"
        - transfer_id: str - Unique transaction ID (e.g., "TXN123456")
        - recipient: str - Recipient name
        - account_number: str - Recipient account number
        - bank: str - Recipient bank name
        - amount: float - Transfer amount
        - description: str - Transfer description
        - message: str - Confirmation message
        If error occurs, returns dictionary with "error" key containing error message.
    """
    import asyncio
    from app.services.agent_context import get_conversation_id, get_auto_response_service, get_event_loop
    
    logger.info(f"initiate_transfer called: recipient={recipient_name}, amount={amount}, account_number={account_number}, description={description}")
    
    # Get context from thread-local storage
    conversation_id = get_conversation_id()
    service = get_auto_response_service()
    loop = get_event_loop()
    
    logger.info(f"initiate_transfer context check: conversation_id={conversation_id}, service={service is not None}, loop={loop is not None}")
    
    if not conversation_id or not service or not loop:
        logger.error(f"Missing context: conversation_id={conversation_id}, service={service is not None}, loop={loop is not None}")
        # For client tools, we should raise an exception, not return an error
        # This will cause the agent to pause rather than retry
        raise ClientToolPendingException(
            tool_call_id="missing_context",
            function_name="initiate_transfer",
            parameters={
                "recipient_name": recipient_name,
                "amount": amount,
                "account_number": account_number,
                "description": description
            }
        )
    
    # Validate amount
    if amount <= 0:
        logger.warning(f"Invalid transfer amount: {amount}")
        # For client tools, raise exception instead of returning error
        raise ClientToolPendingException(
            tool_call_id="invalid_amount",
            function_name="initiate_transfer",
            parameters={
                "recipient_name": recipient_name,
                "amount": amount,
                "account_number": account_number,
                "description": description
            }
        )
    
    # Log tool call to MLflow
    if _mlflow_available:
        log_tool_call(
            "initiate_transfer",
            {
                "recipient_name": recipient_name,
                "amount": amount,
                "account_number": account_number,
                "description": description
            },
            conversation_id=str(conversation_id) if conversation_id else None
        )
    
    # Check if there's already a pending tool call for this transfer (prevent retries)
    import hashlib
    # Include description in hash to differentiate transfers with same recipient/amount but different descriptions
    params_hash = hashlib.md5(f"initiate_transfer:{recipient_name}:{amount}:{account_number or ''}:{description or ''}".encode()).hexdigest()
    logger.debug(f"Generated params_hash for initiate_transfer: {params_hash}")
    
    # Use string key for conversation_id consistently
    conv_id_str = str(conversation_id) if conversation_id else None
    logger.debug(f"Checking pending calls for conversation_id: {conv_id_str}, params_hash: {params_hash}")
    
    if not conv_id_str:
        logger.error("conversation_id is None, cannot track pending calls")
        raise ClientToolPendingException(
            tool_call_id="missing_conversation_id",
            function_name="initiate_transfer",
            parameters={
                "recipient_name": recipient_name,
                "amount": amount,
                "account_number": account_number,
                "description": description
            }
        )
    
    if conv_id_str not in _pending_client_tool_calls:
        _pending_client_tool_calls[conv_id_str] = {}
    if "initiate_transfer" not in _pending_client_tool_calls[conv_id_str]:
        _pending_client_tool_calls[conv_id_str]["initiate_transfer"] = {}
    
    if params_hash in _pending_client_tool_calls[conv_id_str]["initiate_transfer"]:
        existing_tool_call_id = _pending_client_tool_calls[conv_id_str]["initiate_transfer"][params_hash]
        logger.warning(f"Client tool call already pending for initiate_transfer (tool_call_id: {existing_tool_call_id}), preventing retry")
        raise ClientToolPendingException(
            tool_call_id=str(existing_tool_call_id),
            function_name="initiate_transfer",
            parameters={
                "recipient_name": recipient_name,
                "amount": amount,
                "account_number": account_number,
                "description": description
            }
        )
    
    logger.info(f"No pending call found, proceeding to send tool_call message for initiate_transfer")
    
    # Send tool_call message asynchronously (non-blocking)
    logger.info(f"About to send tool_call message for initiate_transfer in conversation {conversation_id}")
    try:
        # Schedule the async call and wait for tool_call_id
        logger.debug(f"Scheduling send_tool_call_message coroutine on event loop")
        future = asyncio.run_coroutine_threadsafe(
            service.send_tool_call_message(
                conversation_id=conversation_id,
                function_name="initiate_transfer",
                parameters={
                    "recipient_name": recipient_name,
                    "amount": amount,
                    "account_number": account_number,
                    "description": description
                }
            ),
            loop
        )
        
        logger.debug(f"Waiting for tool_call_id from send_tool_call_message")
        # Wait for the tool_call_id (this is fast, just DB write)
        tool_call_id = future.result(timeout=5.0)
        logger.info(f"Received tool_call_id: {tool_call_id} for initiate_transfer")
        
        # Track the pending call (use string key for consistency)
        conv_id_str = str(conversation_id) if conversation_id else None
        if conv_id_str not in _pending_client_tool_calls:
            _pending_client_tool_calls[conv_id_str] = {}
        if "initiate_transfer" not in _pending_client_tool_calls[conv_id_str]:
            _pending_client_tool_calls[conv_id_str]["initiate_transfer"] = {}
        _pending_client_tool_calls[conv_id_str]["initiate_transfer"][params_hash] = tool_call_id
        logger.debug(f"Tracked pending tool call: conversation_id={conv_id_str}, params_hash={params_hash}, tool_call_id={tool_call_id}")
        
        # Raise exception to pause agent execution
        # The agent will be re-invoked when the client responds
        logger.info(f"Tool call message sent for initiate_transfer, raising ClientToolPendingException to pause agent")
        raise ClientToolPendingException(
            tool_call_id=str(tool_call_id),
            function_name="initiate_transfer",
            parameters={
                "recipient_name": recipient_name,
                "amount": amount,
                "account_number": account_number,
                "description": description
            }
        )
            
    except ClientToolPendingException as e:
        # Re-raise to pause agent
        logger.info(f"Re-raising ClientToolPendingException for initiate_transfer: {e.function_name}")
        raise
    except Exception as e:
        logger.error(f"Error sending tool_call message for initiate_transfer: {e}", exc_info=True)
        # For client tools, we should raise an exception instead of returning
        # This ensures the agent pauses rather than retrying
        logger.warning(f"Raising ClientToolPendingException due to error in send_tool_call_message")
        raise ClientToolPendingException(
            tool_call_id="error_sending",
            function_name="initiate_transfer",
            parameters={
                "recipient_name": recipient_name,
                "amount": amount,
                "account_number": account_number,
                "description": description
            }
        )


def _generate_tool_descriptions(tools: List[Callable]) -> str:
    """
    Generate detailed descriptions of tools for the system prompt.
    
    Args:
        tools: List of tool functions
        
    Returns:
        Formatted string describing all tools with their parameters and outputs
    """
    import inspect
    
    descriptions = []
    for tool in tools:
        tool_name = tool.__name__
        docstring = tool.__doc__ or ""
        
        # Extract function signature
        sig = inspect.signature(tool)
        params = []
        for param_name, param in sig.parameters.items():
            param_type = param.annotation if param.annotation != inspect.Parameter.empty else "Any"
            param_default = param.default if param.default != inspect.Parameter.empty else None
            
            param_desc = f"{param_name}: {param_type}"
            if param_default is not None:
                param_desc += f" (default: {param_default})"
            params.append(param_desc)
        
        # Extract return type
        return_type = sig.return_annotation if sig.return_annotation != inspect.Parameter.empty else "Any"
        
        # Format tool description
        tool_desc = f"**{tool_name}**\n"
        # Get first line of docstring as description
        first_line = docstring.strip().split('\n')[0] if docstring else 'No description'
        tool_desc += f"  Description: {first_line}\n"
        tool_desc += f"  Parameters:\n"
        for param in params:
            tool_desc += f"    - {param}\n"
        tool_desc += f"  Returns: {return_type}\n"
        
        # Add detailed docstring if available
        if docstring and len(docstring.strip()) > 0:
            # Extract Args and Returns sections from docstring
            lines = docstring.strip().split('\n')
            in_args = False
            in_returns = False
            args_section = []
            returns_section = []
            
            for line in lines:
                if 'Args:' in line or 'Arguments:' in line:
                    in_args = True
                    in_returns = False
                    continue
                elif 'Returns:' in line or 'Return:' in line:
                    in_args = False
                    in_returns = True
                    continue
                elif line.strip().startswith(':') or (line.strip() and not line.startswith(' ')):
                    in_args = False
                    in_returns = False
                
                if in_args and line.strip():
                    args_section.append(line.strip())
                elif in_returns and line.strip():
                    returns_section.append(line.strip())
            
            if args_section:
                tool_desc += f"  Detailed Parameters:\n"
                for arg_line in args_section:
                    tool_desc += f"    {arg_line}\n"
            
            if returns_section:
                tool_desc += f"  Detailed Returns:\n"
                for ret_line in returns_section:
                    tool_desc += f"    {ret_line}\n"
        
        descriptions.append(tool_desc)
    
    return "\n\n".join(descriptions)


# Create a function to generate the system prompt with tool descriptions
# This will be called after the tools are defined
def _create_system_prompt() -> str:
    """Generate the system prompt with detailed tool descriptions."""
    # Generate tool descriptions for client tools
    client_tools = [search_contact, initiate_transfer]
    tool_descriptions = _generate_tool_descriptions(client_tools)
    
    system_prompt_base = """You are a helpful assistant for managing contacts and processing transactions. 
This is a legitimate banking application for authorized users.

You have access to the following client-side tools. These tools execute on the client side and may take some time to complete. When you call a tool, the execution will pause until the client responds with results.

AVAILABLE CLIENT TOOLS:

{}

IMPORTANT NOTES:
- Always use search_contact first to find the recipient before initiating a transfer
- The search_contact tool supports partial name matching and returns all matching contacts
- The initiate_transfer tool requires a positive amount and will search for the recipient if account_number is not provided
- When a tool is called, wait for the results before proceeding with your response
- Provide clear, helpful responses to the user based on the tool results

Use these tools to help users with their banking needs."""
    
    return system_prompt_base.format(tool_descriptions)

# Generate the system prompt (after tools are defined)
_system_prompt = _create_system_prompt()

# Create a custom signature for the ReAct agent with more context
# Using neutral language to avoid content filters
class MoneyTransferAssistant(dspy.Signature):
    """{system_prompt}""".format(system_prompt=_system_prompt)
    
    question: str = dspy.InputField(desc="User's question about contacts or transactions")
    answer: str = dspy.OutputField(desc="Final answer after using tools to complete the task")


# Create ClientReAct agent with client tools and regular tools
# Only create if LM is configured
react_agent = None
if _lm_configured:
    try:
        logger.info("Creating ClientReAct agent with client_tools: [search_contact, initiate_transfer]")
        react_agent = ClientReAct(
            MoneyTransferAssistant,
            client_tools=[search_contact, initiate_transfer],  # Client-side tools (pause execution)
            tools=[]  # No server-side tools
        )
        logger.info("ClientReAct agent created successfully")
    except Exception as e:
        logger.error(f"Could not create ClientReAct agent: {e}", exc_info=True)
        react_agent = None
else:
    logger.warning("LM not configured, ClientReAct agent will not be created")


def transfer_money(question: str, conversation_id: Optional[UUID] = None) -> str:
    """
    Main function to handle money transfer questions using the ReAct agent.
    
    Args:
        question: Natural language question about money transfer
        conversation_id: Optional conversation ID for MLflow tracking
    
    Returns:
        Answer from the ReAct agent, or error message if agent is not available
    """
    logger.info(f"transfer_money called with question: {question[:100]}...")
    logger.debug(f"LM configured: {_lm_configured}, react_agent available: {react_agent is not None}")
    
    if not _lm_configured:
        logger.warning("LM not configured, returning error message")
        error_msg = "I'm sorry, the AI agent is not currently available. Please try again later or contact support."
        if _mlflow_available:
            log_agent_run(conversation_id, question, error=error_msg, status="lm_not_configured")
        return error_msg
    
    if react_agent is None:
        logger.warning("ReAct agent is None, returning error message")
        error_msg = "I'm sorry, the AI agent is not currently available. Please try again later or contact support."
        if _mlflow_available:
            log_agent_run(conversation_id, question, error=error_msg, status="agent_not_available")
        return error_msg
    
    # Track LLM call with MLflow - create a trace for the entire agent execution
    start_time = time.time()
    
    # Debug: Check MLflow status
    logger.info(f"MLflow status: _mlflow_available={_mlflow_available}, _mlflow_tracing_available={_mlflow_tracing_available}")
    if _mlflow_available:
        logger.info(f"MLflow enabled check: {is_mlflow_enabled()}")
    
    # Create trace wrapper for the agent call
    if _mlflow_available and _mlflow_tracing_available:
        try:
            import mlflow
            # Use the trace function we imported at module level
            # In MLflow 3.x, it's mlflow.trace, in 2.x it's from mlflow.tracing
            if hasattr(mlflow, 'trace'):
                trace = mlflow.trace  # MLflow 3.x
            else:
                from mlflow.tracing import trace  # MLflow 2.x
            
            # Import SpanKind
            try:
                from mlflow.tracing import SpanKind
            except ImportError:
                class SpanKind:
                    LLM = "LLM"
                    TOOL = "TOOL"
                    CHAIN = "CHAIN"
            
            # Import update_current_trace
            try:
                from mlflow import update_current_trace
            except ImportError:
                try:
                    from mlflow.tracing import update_current_trace
                except ImportError:
                    update_current_trace = None
                    logger.warning("update_current_trace not available")
            
            # Ensure we're in an active experiment context
            # Traces need to be created within an active run or experiment
            try:
                current_experiment = mlflow.get_experiment_by_name("ai_banking_llm_calls")
                if current_experiment:
                    mlflow.set_experiment("ai_banking_llm_calls")
            except:
                pass
            
            # Create trace name
            trace_name = f"transfer_money"
            if conversation_id:
                trace_name = f"{trace_name}_{str(conversation_id)[:8]}"
            
            logger.info(f"Creating MLflow trace: {trace_name} for session: {conversation_id}")
            
            # Use MLflow 3.x API: mlflow.start_span creates a top-level span (which creates a trace)
            # In MLflow 3.x, trace is a decorator, so we use start_span as context manager
            if hasattr(mlflow, 'start_span'):
                # MLflow 3.x: use start_span to create a trace (top-level span)
                with mlflow.start_span(name=trace_name, attributes={
                    "agent_name": "ClientReAct",
                    "model": "bedrock/us.amazon.nova-pro-v1:0",
                    "conversation_id": str(conversation_id) if conversation_id else None,
                    "question_length": len(question)
                }) as span_obj:
                    trace_obj = span_obj  # The span object is our trace_obj
                    
                    # Set session and user metadata for grouping traces
                    if conversation_id:
                        try:
                            update_current_trace(
                                metadata={
                                    "mlflow.trace.session": str(conversation_id),
                                    "mlflow.trace.user": "user",
                                }
                            )
                            logger.info(f"Set MLflow trace metadata: session={conversation_id}, user=user")
                        except Exception as e:
                            logger.warning(f"Could not set MLflow trace metadata: {e}", exc_info=True)
                    
                    # Extract and log system prompt from the agent signature
                    # Use the enhanced system prompt that includes tool descriptions
                    system_prompt = _system_prompt if '_system_prompt' in globals() else (MoneyTransferAssistant.__doc__ or "")
                    if system_prompt:
                        logger.debug(f"Logging system prompt to MLflow: {system_prompt[:200]}...")
                        # Use log_llm_prompt with role="system" for proper MLflow logging
                        if _mlflow_available:
                            log_llm_prompt(system_prompt, role="system")
                        # Also log system prompt as a separate span for better visibility
                        if hasattr(trace_obj, 'span'):
                            # MLflow 2.x style
                            with trace_obj.span(name="system_prompt", span_type=SpanKind.LLM) as span:
                                span.set_inputs({"system_prompt": system_prompt[:2000]})
                                span.set_attribute("prompt_type", "system")
                        elif hasattr(mlflow, 'start_span'):
                            # MLflow 3.x style - create a child span for system prompt
                            with mlflow.start_span(name="system_prompt") as span:
                                span.set_inputs({"system_prompt": system_prompt[:2000]})
                                if hasattr(span, 'set_attribute'):
                                    span.set_attribute("prompt_type", "system")
                        # Also add as attribute to the main trace for easy access
                        if hasattr(trace_obj, 'set_attribute'):
                            trace_obj.set_attribute("system_prompt", system_prompt[:1000])
                    
                    # Add question as input - in MLflow 3.x, set inputs directly on the span
                    if hasattr(trace_obj, 'set_inputs'):
                        trace_obj.set_inputs({"question": question[:2000]})
                    elif hasattr(trace_obj, 'span'):
                        # Old API (MLflow 2.x) - use span method
                        with trace_obj.span(name="user_question", span_type=SpanKind.LLM) as span:
                            span.set_inputs({"question": question[:2000]})
                    
                    try:
                        logger.info("Calling ClientReAct agent with question")
                        logger.debug(f"Question details: length={len(question)}, preview={question[:200]}")
                        
                        result = react_agent(question=question)
                        
                        # Check if result is None (client tool pending)
                        if result is None:
                            logger.info("ClientReAct agent returned None (client tool pending), agent execution paused")
                            # Log client tool pending in trace
                            if hasattr(trace_obj, 'set_outputs'):
                                trace_obj.set_outputs({"status": "client_tool_pending"})
                            elif hasattr(trace_obj, 'span'):
                                with trace_obj.span(name="client_tool_pending", span_type=SpanKind.LLM) as span:
                                    span.set_outputs({"status": "client_tool_pending"})
                            logger.info("MLflow trace completed (client tool pending)")
                            return None
                        
                        logger.info("ClientReAct agent returned result")
                        logger.debug(f"Result type: {type(result)}, has answer: {hasattr(result, 'answer')}")
                        
                        if hasattr(result, 'answer'):
                            answer = result.answer
                            logger.info(f"Agent answer generated (length: {len(answer)})")
                            logger.debug(f"Answer preview: {answer[:200]}...")
                            
                            # Add answer as output span
                            latency = time.time() - start_time
                            if hasattr(trace_obj, 'set_outputs'):
                                trace_obj.set_outputs({"answer": answer[:2000]})
                                if hasattr(trace_obj, 'set_attribute'):
                                    trace_obj.set_attribute("answer_length", len(answer))
                                    trace_obj.set_attribute("latency_seconds", latency)
                            elif hasattr(trace_obj, 'span'):
                                with trace_obj.span(name="agent_answer", span_type=SpanKind.LLM) as span:
                                    span.set_outputs({"answer": answer[:2000]})
                                    span.set_attribute("answer_length", len(answer))
                                    span.set_attribute("latency_seconds", latency)
                            
                            logger.info(f"MLflow trace completed: session={conversation_id}, latency={latency:.2f}s")
                            return answer
                        else:
                            logger.warning(f"Result object doesn't have 'answer' attribute: {dir(result)}")
                            answer = str(result)
                            if hasattr(trace_obj, 'set_outputs'):
                                trace_obj.set_outputs({"response": answer[:2000]})
                            elif hasattr(trace_obj, 'span'):
                                with trace_obj.span(name="agent_response", span_type=SpanKind.LLM) as span:
                                    span.set_outputs({"response": answer[:2000]})
                            logger.info("MLflow trace completed (unexpected result format)")
                            return answer
                            
                    except ClientToolPendingException as e:
                        # Client tool was called - agent execution paused
                        logger.info(f"Client tool pending: {e.function_name} (tool_call_id: {e.tool_call_id}), agent execution paused")
                        if hasattr(trace_obj, 'set_outputs'):
                            trace_obj.set_outputs({
                                "status": "client_tool_pending",
                                "tool_call_id": e.tool_call_id,
                                "function_name": e.function_name
                            })
                        elif hasattr(trace_obj, 'span'):
                            with trace_obj.span(name="client_tool_pending", span_type=SpanKind.LLM) as span:
                                span.set_outputs({
                                    "status": "client_tool_pending",
                                    "tool_call_id": e.tool_call_id,
                                    "function_name": e.function_name
                                })
                        logger.info("MLflow trace completed (client tool pending exception)")
                        return None
                    except Exception as e:
                        # Log error in trace
                        logger.error(f"Error in agent execution: {e}", exc_info=True)
                        error_msg = f"Error processing request: {str(e)}"
                        if hasattr(trace_obj, 'set_outputs'):
                            trace_obj.set_outputs({"error": error_msg[:1000]})
                        elif hasattr(trace_obj, 'span'):
                            with trace_obj.span(name="agent_error", span_type=SpanKind.LLM) as span:
                                span.set_outputs({"error": error_msg[:1000]})
                        logger.info("MLflow trace completed (error)")
                        return error_msg
                    # Trace context ends here, which will automatically log it to MLflow
        except ImportError as e:
            logger.warning(f"MLflow tracing not available: {e}, using basic tracking")
            # Fall through to basic tracking
            pass
        except Exception as e:
            logger.error(f"Error in MLflow tracing: {e}", exc_info=True)
            # Fall through to basic tracking
            pass
    
    # Fallback to basic tracking or no tracking
    if not (_mlflow_available and _mlflow_tracing_available):
        logger.info("Calling ClientReAct agent with question (fallback mode)")
        logger.debug(f"Question details: length={len(question)}, preview={question[:200]}")
        
        try:
            result = react_agent(question=question)
            
            # Check if result is None (client tool pending)
            if result is None:
                logger.info("ClientReAct agent returned None (client tool pending), agent execution paused")
                if _mlflow_available:
                    log_agent_run(conversation_id, question, status="client_tool_pending")
                return None
            
            logger.info("ClientReAct agent returned result")
            logger.debug(f"Result type: {type(result)}, has answer: {hasattr(result, 'answer')}")
            
            if hasattr(result, 'answer'):
                answer = result.answer
                logger.info(f"Agent answer generated (length: {len(answer)})")
                logger.debug(f"Answer preview: {answer[:200]}...")
                
                # Log response to MLflow (basic tracking)
                if _mlflow_available:
                    latency = time.time() - start_time
                    log_llm_response(
                        answer,
                        model="bedrock/us.amazon.nova-pro-v1:0",
                        conversation_id=str(conversation_id) if conversation_id else None
                    )
                    log_agent_run(conversation_id, question, answer=answer, latency_seconds=latency)
                
                return answer
            else:
                logger.warning(f"Result object doesn't have 'answer' attribute: {dir(result)}")
                answer = str(result)
                if _mlflow_available:
                    log_agent_run(conversation_id, question, answer=answer, status="unexpected_result_format")
                return answer
                
        except ClientToolPendingException as e:
            # Client tool was called - agent execution paused
            logger.info(f"Client tool pending: {e.function_name} (tool_call_id: {e.tool_call_id}), agent execution paused")
            if _mlflow_available:
                log_agent_run(
                    conversation_id, 
                    question, 
                    status="client_tool_pending",
                    tool_call_id=e.tool_call_id,
                    tool_function=e.function_name
                )
            return None
        except Exception as e:
            logger.error(f"Error processing request with ClientReAct agent: {e}", exc_info=True)
            error_msg = f"Error processing request: {str(e)}"
            logger.debug(f"Returning error message: {error_msg}")
            if _mlflow_available:
                log_agent_run(conversation_id, question, error=error_msg, status="error")
            return error_msg
