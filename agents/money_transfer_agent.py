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


def search_contact(query: str) -> list:
    """
    Search for contacts by name, account number, or email.
    Supports partial matches and returns all matching contacts.
    
    This function creates a tool_call message and returns immediately.
    The client will execute the search and send results back.
    The agent will be re-invoked when the tool_call response is received.
    
    Args:
        query: Search query (name, account number, or email)
    
    Returns:
        Empty list (tool_call is sent, agent will be re-invoked with results)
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
    
    Args:
        recipient_name: Name of the recipient
        amount: Transfer amount (must be positive)
        account_number: Optional account number (if not provided, will search by name)
        description: Optional transfer description
    
    Returns:
        JSON string with transfer confirmation or error message
    """
    logger.info(f"initiate_transfer called: recipient={recipient_name}, amount={amount}, account_number={account_number}")
    
    if amount <= 0:
        logger.warning(f"Invalid transfer amount: {amount}")
        return json.dumps({"error": "Transfer amount must be positive"})
    
    # If account number not provided, search for contact
    recipient = None
    if account_number:
        logger.debug(f"Searching by account number: {account_number}")
        for contact in CONTACTS_DB:
            if contact["account_number"] == account_number:
                recipient = contact
                logger.info(f"Recipient found by account number: {recipient['name']}")
                break
    else:
        logger.debug(f"Searching by recipient name: {recipient_name}")
        for contact in CONTACTS_DB:
            if recipient_name.lower() in contact["name"].lower():
                recipient = contact
                logger.info(f"Recipient found by name: {recipient['name']}")
                break
    
    if not recipient:
        logger.warning(f"Recipient not found: {recipient_name}")
        return json.dumps({"error": f"Recipient '{recipient_name}' not found"})
    
    # Simulate transfer initiation
    transfer_id = f"TXN{hash(f'{recipient_name}{amount}') % 1000000:06d}"
    logger.info(f"Generating transfer ID: {transfer_id}")
    
    result = {
        "status": "success",
        "transfer_id": transfer_id,
        "recipient": recipient["name"],
        "account_number": recipient["account_number"],
        "bank": recipient["bank"],
        "amount": amount,
        "description": description,
        "message": f"Transfer of ${amount:.2f} to {recipient['name']} initiated successfully"
    }
    
    logger.info(f"Transfer initiated successfully: {transfer_id} for ${amount} to {recipient['name']}")
    return json.dumps(result)


# Create a custom signature for the ReAct agent with more context
# Using neutral language to avoid content filters
class MoneyTransferAssistant(dspy.Signature):
    """You are a helpful assistant for managing contacts and processing transactions. 
    Use the search_contact tool to find contact information and initiate_transfer tool to process transactions.
    This is a legitimate banking application for authorized users."""
    
    question: str = dspy.InputField(desc="User's question about contacts or transactions")
    answer: str = dspy.OutputField(desc="Final answer after using tools to complete the task")


# Create ClientReAct agent with client tools and regular tools
# Only create if LM is configured
react_agent = None
if _lm_configured:
    try:
        logger.info("Creating ClientReAct agent with client_tools: [search_contact], tools: [initiate_transfer]")
        react_agent = ClientReAct(
            MoneyTransferAssistant,
            client_tools=[search_contact],  # Client-side tool (pauses execution)
            tools=[initiate_transfer]       # Regular server-side tool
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
