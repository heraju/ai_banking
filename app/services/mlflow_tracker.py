"""
MLflow tracking service for LLM observability.
Tracks LLM calls, prompts, responses, token usage, and latency using MLflow's LLM tracking APIs.
"""
import mlflow
import logging
import time
from typing import Optional, Dict, Any, List
from uuid import UUID
from contextlib import contextmanager

logger = logging.getLogger(__name__)

_mlflow_initialized = False
_mlflow_enabled = False

# Try to import MLflow tracing features (available in MLflow 2.8+)
# In MLflow 3.x, the API changed - use mlflow.trace (decorator) or mlflow.start_span
try:
    import mlflow
    # Check if mlflow.trace exists (MLflow 3.x style)
    if hasattr(mlflow, 'trace'):
        _mlflow_tracing_available = True
        trace = mlflow.trace  # Use as decorator or context manager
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
        
        # Try to get get_current_trace
        try:
            from mlflow.tracing import get_current_trace
        except ImportError:
            try:
                from mlflow import get_current_trace
            except ImportError:
                # In MLflow 3.x, might need to use different API
                try:
                    from mlflow.tracing.trace import get_current_trace
                except ImportError:
                    get_current_trace = None
        
        # Try to import update_current_trace
        try:
            from mlflow.tracing import update_current_trace
            _mlflow_update_trace_available = True
        except ImportError:
            try:
                from mlflow import update_current_trace
                _mlflow_update_trace_available = True
            except ImportError:
                _mlflow_update_trace_available = False
                logger.debug("update_current_trace not available")
    else:
        # Try old API (MLflow 2.8-2.x)
        try:
            from mlflow.tracing import trace, SpanKind, get_current_trace
            _mlflow_tracing_available = True
        except ImportError:
            _mlflow_tracing_available = False
        
        # Try to import update_current_trace
        if _mlflow_tracing_available:
            try:
                from mlflow.tracing import update_current_trace
                _mlflow_update_trace_available = True
            except ImportError:
                try:
                    from mlflow import update_current_trace
                    _mlflow_update_trace_available = True
                except ImportError:
                    _mlflow_update_trace_available = False
                    logger.debug("update_current_trace not available")
except Exception as e:
    _mlflow_tracing_available = False
    _mlflow_update_trace_available = False
    logger.warning(f"MLflow tracing not available: {e}")


def initialize_mlflow(tracking_uri: Optional[str] = None, experiment_name: str = "ai_banking_llm_calls", enabled: bool = True):
    """
    Initialize MLflow tracking.
    
    Args:
        tracking_uri: MLflow tracking URI (default: local file store)
        experiment_name: Name of the MLflow experiment
        enabled: Whether to enable MLflow tracking
    """
    global _mlflow_initialized, _mlflow_enabled
    
    _mlflow_enabled = enabled
    
    if not enabled:
        logger.info("MLflow tracking is disabled")
        return
    
    try:
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
            logger.info(f"MLflow tracking URI set to: {tracking_uri}")
        else:
            logger.info("Using default MLflow tracking URI (local file store)")
        
        # Set or create experiment
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(experiment_name)
                logger.info(f"Created MLflow experiment: {experiment_name} (id: {experiment_id})")
            else:
                mlflow.set_experiment(experiment_name)
                logger.info(f"Using existing MLflow experiment: {experiment_name} (id: {experiment.experiment_id})")
        except Exception as e:
            logger.warning(f"Could not set MLflow experiment: {e}")
            # Try to use default experiment
            logger.info("Using default MLflow experiment")
        
        _mlflow_initialized = True
        logger.info("MLflow tracking initialized successfully")
        logger.info(f"MLflow experiment: {experiment_name}, tracking URI: {mlflow.get_tracking_uri()}")
        logger.info(f"MLflow tracing available: {_mlflow_tracing_available}, update_trace available: {_mlflow_update_trace_available}")
        
    except Exception as e:
        logger.error(f"Could not initialize MLflow tracking: {e}", exc_info=True)
        _mlflow_initialized = False
        _mlflow_enabled = False


def is_mlflow_enabled() -> bool:
    """Check if MLflow tracking is enabled and initialized"""
    return _mlflow_enabled and _mlflow_initialized


@contextmanager
def track_llm_call(
    conversation_id: Optional[UUID] = None,
    user_message: Optional[str] = None,
    agent_name: Optional[str] = None,
    **kwargs
):
    """
    Context manager to track an LLM call using MLflow traces.
    Creates a trace for the LLM call that will show up in MLflow UI.
    
    Usage:
        with track_llm_call(conversation_id=conv_id, user_message=msg):
            result = agent(question=msg)
    
    Args:
        conversation_id: Optional conversation ID (used as session ID for grouping)
        user_message: Optional user message/input
        agent_name: Optional agent name
        **kwargs: Additional metadata to log
    """
    if not is_mlflow_enabled():
        yield
        return
    
    start_time = time.time()
    trace_id = None
    
    try:
        # Use MLflow tracing if available
        if _mlflow_tracing_available:
            # Ensure we're in an active experiment context
            try:
                current_experiment = mlflow.get_experiment_by_name("ai_banking_llm_calls")
                if current_experiment:
                    mlflow.set_experiment("ai_banking_llm_calls")
            except:
                pass
            
            # Create trace name with conversation context
            trace_name = f"llm_call_{agent_name or 'agent'}"
            if conversation_id:
                trace_name = f"{trace_name}_{str(conversation_id)[:8]}"
            
            # Create attributes for the trace
            trace_attributes = {
                "agent_name": agent_name or "unknown",
                "user_message_length": len(user_message) if user_message else 0,
                **{k: str(v)[:500] for k, v in kwargs.items() if v is not None}
            }
            
            # Use conversation_id as session_id tag for grouping traces
            trace_attributes["conversation_id"] = str(conversation_id) if conversation_id else None
            
            logger.info(f"Creating MLflow trace: {trace_name} for session: {conversation_id}")
            
            # Use MLflow tracing to create a trace
            # In MLflow 3.x, trace is a decorator, use start_span for context manager
            # Note: Traces are automatically associated with the active experiment
            if hasattr(mlflow, 'start_span'):
                # MLflow 3.x style - use mlflow.start_span to create a trace (top-level span)
                with mlflow.start_span(name=trace_name, attributes=trace_attributes) as span_obj:
                    trace_obj = span_obj  # The span object is our trace_obj
                    # Set session and user metadata for grouping traces (for sessions view in MLflow UI)
                    # MLflow requires specific metadata keys: mlflow.trace.user and mlflow.trace.session
                    if conversation_id and _mlflow_update_trace_available:
                        try:
                            update_current_trace(
                                metadata={
                                    "mlflow.trace.session": str(conversation_id),
                                    "mlflow.trace.user": "user",  # You can customize this based on your auth
                                }
                            )
                            logger.info(f"Set MLflow trace metadata: session={conversation_id}, user=user")
                        except Exception as e:
                            logger.warning(f"Could not set MLflow trace metadata: {e}", exc_info=True)
                    
                    trace_id = getattr(trace_obj, 'info', {}).get('request_id') if hasattr(trace_obj, 'info') else None
                    
                    # Log input as a span
                    if user_message:
                        with trace_obj.span(name="user_input", span_type=SpanKind.LLM) as span:
                            span.set_inputs({"message": user_message[:2000]})
                    
                    yield trace_obj
                    
                    # Calculate latency
                    latency = time.time() - start_time
                    
                    # Log latency as trace attribute
                    if hasattr(trace_obj, 'set_attribute'):
                        trace_obj.set_attribute("latency_seconds", latency)
                    
                    logger.info(f"MLflow tracked LLM call: trace_id={trace_id}, session={conversation_id}, latency={latency:.2f}s")
                    # Trace context ends here, which will automatically log it to MLflow
            else:
                # Fallback: try old API
                with trace(trace_name, attributes=trace_attributes) as trace_obj:
                    # Same code as above
                    if conversation_id and _mlflow_update_trace_available:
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
                    
                    trace_id = getattr(trace_obj, 'info', {}).get('request_id') if hasattr(trace_obj, 'info') else None
                    
                    if user_message:
                        with trace_obj.span(name="user_input", span_type=SpanKind.LLM) as span:
                            span.set_inputs({"message": user_message[:2000]})
                    
                    yield trace_obj
                    
                    latency = time.time() - start_time
                    if hasattr(trace_obj, 'set_attribute'):
                        trace_obj.set_attribute("latency_seconds", latency)
                    
                    logger.info(f"MLflow tracked LLM call: trace_id={trace_id}, session={conversation_id}, latency={latency:.2f}s")
        else:
            # Fallback to basic run tracking if tracing not available
            with mlflow.start_run(run_name=f"llm_call_{int(start_time)}", nested=True) as run:
                if conversation_id:
                    mlflow.set_tag("session_id", str(conversation_id))
                    mlflow.log_param("conversation_id", str(conversation_id))
                if user_message:
                    mlflow.log_param("user_message", user_message[:500])
                if agent_name:
                    mlflow.log_param("agent_name", agent_name)
                latency = time.time() - start_time
                mlflow.log_metric("latency_seconds", latency)
                yield run
            
    except Exception as e:
        logger.error(f"Error tracking LLM call in MLflow: {e}", exc_info=True)
        # Fallback to basic run tracking if tracing fails
        try:
            with mlflow.start_run(run_name=f"llm_call_{int(start_time)}", nested=True) as run:
                if conversation_id:
                    mlflow.set_tag("session_id", str(conversation_id))
                    mlflow.log_param("conversation_id", str(conversation_id))
                if user_message:
                    mlflow.log_param("user_message", user_message[:500])
                if agent_name:
                    mlflow.log_param("agent_name", agent_name)
                latency = time.time() - start_time
                mlflow.log_metric("latency_seconds", latency)
                yield run
        except Exception as e2:
            logger.error(f"Error in fallback MLflow tracking: {e2}", exc_info=True)
            yield None


def log_llm_prompt(prompt: str, role: str = "user", **kwargs):
    """
    Log an LLM prompt as a span in the current trace.
    
    Args:
        prompt: The prompt text
        role: Role of the prompt (user, assistant, system)
        **kwargs: Additional metadata
    """
    if not is_mlflow_enabled():
        return
    
    try:
        # Try to get current trace and add a span
        if _mlflow_tracing_available and get_current_trace is not None:
            try:
                current_trace = get_current_trace()
                
                if current_trace:
                    # Check if it's MLflow 3.x style (span object) or 2.x style (trace object with span method)
                    if hasattr(current_trace, 'span'):
                        # MLflow 2.x style
                        with current_trace.span(name=f"prompt_{role}", span_type=SpanKind.LLM) as span:
                            span.set_inputs({"prompt": prompt[:2000]})
                            span.set_attribute("prompt_length", len(prompt))
                            for key, value in kwargs.items():
                                span.set_attribute(f"prompt_{role}_{key}", str(value)[:500])
                        return
                    elif hasattr(mlflow, 'start_span'):
                        # MLflow 3.x style - create a child span
                        with mlflow.start_span(name=f"prompt_{role}") as span:
                            span.set_inputs({"prompt": prompt[:2000]})
                            if hasattr(span, 'set_attribute'):
                                span.set_attribute("prompt_length", len(prompt))
                                for key, value in kwargs.items():
                                    span.set_attribute(f"prompt_{role}_{key}", str(value)[:500])
                        return
            except Exception as e:
                logger.debug(f"Could not get current trace for prompt logging: {e}")
                # Fall through to basic logging
        
        # Fallback to basic logging if no active trace or tracing not available
        mlflow.log_text(prompt, f"prompt_{role}.txt")
        mlflow.log_param(f"prompt_{role}_length", len(prompt))
        for key, value in kwargs.items():
            mlflow.log_param(f"prompt_{role}_{key}", str(value)[:500])
            
    except Exception as e:
        logger.error(f"Error logging LLM prompt to MLflow: {e}", exc_info=True)
        # Fallback to basic logging
        try:
            mlflow.log_text(prompt, f"prompt_{role}.txt")
            mlflow.log_param(f"prompt_{role}_length", len(prompt))
        except:
            pass


def log_llm_response(
    response: str,
    token_count: Optional[int] = None,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    model: Optional[str] = None,
    **kwargs
):
    """
    Log an LLM response as a span in the current trace.
    
    Args:
        response: The response text
        token_count: Total token count (if available)
        input_tokens: Input token count (if available)
        output_tokens: Output token count (if available)
        model: Model name/identifier
        **kwargs: Additional metadata
    """
    if not is_mlflow_enabled():
        return
    
    try:
        # Try to get current trace and add a span
        if _mlflow_tracing_available and get_current_trace is not None:
            try:
                current_trace = get_current_trace()
                
                if current_trace:
                    # Check if it's MLflow 3.x style (span object) or 2.x style (trace object with span method)
                    if hasattr(current_trace, 'span'):
                        # MLflow 2.x style
                        with current_trace.span(name="llm_response", span_type=SpanKind.LLM) as span:
                            span.set_outputs({"response": response[:2000]})
                            span.set_attribute("response_length", len(response))
                            
                            if token_count is not None:
                                span.set_attribute("total_tokens", token_count)
                            if input_tokens is not None:
                                span.set_attribute("input_tokens", input_tokens)
                            if output_tokens is not None:
                                span.set_attribute("output_tokens", output_tokens)
                            if model:
                                span.set_attribute("model", model)
                            
                            for key, value in kwargs.items():
                                span.set_attribute(f"response_{key}", str(value)[:500])
                        return
                    elif hasattr(mlflow, 'start_span'):
                        # MLflow 3.x style - create a child span
                        with mlflow.start_span(name="llm_response") as span:
                            span.set_outputs({"response": response[:2000]})
                            if hasattr(span, 'set_attribute'):
                                span.set_attribute("response_length", len(response))
                                
                                if token_count is not None:
                                    span.set_attribute("total_tokens", token_count)
                                if input_tokens is not None:
                                    span.set_attribute("input_tokens", input_tokens)
                                if output_tokens is not None:
                                    span.set_attribute("output_tokens", output_tokens)
                                if model:
                                    span.set_attribute("model", model)
                                
                                for key, value in kwargs.items():
                                    span.set_attribute(f"response_{key}", str(value)[:500])
                        return
            except Exception as e:
                logger.debug(f"Could not get current trace for response logging: {e}")
                # Fall through to basic logging
        
        # Fallback to basic logging if no active trace or tracing not available
        # Use nested run to avoid parameter conflicts - each call gets a unique nested run
        import uuid
        try:
            active_run = mlflow.active_run()
            # Create unique run name with timestamp and UUID to avoid conflicts
            unique_id = str(uuid.uuid4())[:8]
            run_name = f"llm_response_{int(time.time() * 1000)}_{unique_id}"
            
            if active_run:
                # We're in an active run, use nested run to avoid conflicts
                with mlflow.start_run(nested=True, run_name=run_name) as nested_run:
                    mlflow.log_text(response, "response.txt")
                    mlflow.log_metric("response_length", len(response))
                    
                    if token_count is not None:
                        mlflow.log_metric("total_tokens", token_count)
                    if input_tokens is not None:
                        mlflow.log_metric("input_tokens", input_tokens)
                    if output_tokens is not None:
                        mlflow.log_metric("output_tokens", output_tokens)
                    if model:
                        mlflow.log_param("model", model)
                    
                    # Log kwargs as metrics where possible to avoid param conflicts
                    for key, value in kwargs.items():
                        try:
                            # Try to convert to numeric for metrics
                            numeric_value = float(value) if isinstance(value, (int, float)) else None
                            if numeric_value is not None:
                                mlflow.log_metric(f"response_{key}", numeric_value)
                            else:
                                mlflow.log_param(f"response_{key}", str(value)[:500])
                        except (ValueError, TypeError):
                            mlflow.log_param(f"response_{key}", str(value)[:500])
            else:
                # No active run, create a new one
                with mlflow.start_run(run_name=run_name) as run:
                    mlflow.log_text(response, "response.txt")
                    mlflow.log_metric("response_length", len(response))
                    
                    if token_count is not None:
                        mlflow.log_metric("total_tokens", token_count)
                    if input_tokens is not None:
                        mlflow.log_metric("input_tokens", input_tokens)
                    if output_tokens is not None:
                        mlflow.log_metric("output_tokens", output_tokens)
                    if model:
                        mlflow.log_param("model", model)
                    
                    # Log kwargs as metrics where possible to avoid param conflicts
                    for key, value in kwargs.items():
                        try:
                            numeric_value = float(value) if isinstance(value, (int, float)) else None
                            if numeric_value is not None:
                                mlflow.log_metric(f"response_{key}", numeric_value)
                            else:
                                mlflow.log_param(f"response_{key}", str(value)[:500])
                        except (ValueError, TypeError):
                            mlflow.log_param(f"response_{key}", str(value)[:500])
        except Exception as run_error:
            logger.debug(f"Could not create nested run for response logging: {run_error}")
            # Last resort: try to log as metric only (metrics can be logged multiple times)
            try:
                mlflow.log_metric("response_length", len(response))
                if token_count is not None:
                    mlflow.log_metric("total_tokens", token_count)
            except Exception as metric_error:
                logger.debug(f"Could not log metrics: {metric_error}")
            
    except Exception as e:
        logger.error(f"Error logging LLM response to MLflow: {e}", exc_info=True)
        # Fallback: try to log as metric only (metrics can be logged multiple times)
        try:
            mlflow.log_metric("response_length", len(response))
        except Exception as metric_error:
            logger.debug(f"Could not log response_length metric: {metric_error}")


def log_tool_call(function_name: str, parameters: Dict[str, Any], result: Any = None, **kwargs):
    """
    Log a tool call as a span in the current trace.
    
    Args:
        function_name: Name of the tool function
        parameters: Tool parameters
        result: Tool result (if available)
        **kwargs: Additional metadata
    """
    if not is_mlflow_enabled():
        return
    
    try:
        # Try to add as a span in the current trace
        if _mlflow_tracing_available and get_current_trace is not None:
            try:
                current_trace = get_current_trace()
                
                if current_trace:
                    # Check if it's MLflow 3.x style (span object) or 2.x style (trace object with span method)
                    if hasattr(current_trace, 'span'):
                        # MLflow 2.x style
                        with current_trace.span(name=f"tool_{function_name}", span_type=SpanKind.LLM) as span:
                            span.set_inputs({"function": function_name, "parameters": parameters})
                            if result is not None:
                                span.set_outputs({"result": result if isinstance(result, (dict, list)) else {"result": str(result)}})
                            for key, value in kwargs.items():
                                span.set_attribute(f"tool_{key}", str(value)[:500])
                        return
                    elif hasattr(mlflow, 'start_span'):
                        # MLflow 3.x style - create a child span
                        with mlflow.start_span(name=f"tool_{function_name}") as span:
                            span.set_inputs({"function": function_name, "parameters": parameters})
                            if result is not None:
                                span.set_outputs({"result": result if isinstance(result, (dict, list)) else {"result": str(result)}})
                            for key, value in kwargs.items():
                                if hasattr(span, 'set_attribute'):
                                    span.set_attribute(f"tool_{key}", str(value)[:500])
                        return
            except Exception as e:
                logger.debug(f"Could not get current trace for tool call logging: {e}")
                # Fall through to basic logging
        
        # Fallback to basic logging if no active trace or tracing not available
        mlflow.log_param("tool_function", function_name)
        mlflow.log_dict(parameters, "tool_parameters.json")
        
        if result is not None:
            if isinstance(result, (dict, list)):
                mlflow.log_dict(result if isinstance(result, dict) else {"result": result}, "tool_result.json")
            else:
                mlflow.log_param("tool_result", str(result)[:500])
        
        for key, value in kwargs.items():
            mlflow.log_param(f"tool_{key}", str(value)[:500])
            
    except Exception as e:
        logger.error(f"Error logging tool call to MLflow: {e}", exc_info=True)


def log_agent_run(
    conversation_id: Optional[UUID],
    question: str,
    answer: Optional[str] = None,
    error: Optional[str] = None,
    **kwargs
):
    """
    Log a complete agent run as a trace.
    This creates a trace that groups all LLM calls for a single agent execution.
    Uses conversation_id as session_id for grouping related traces.
    
    Args:
        conversation_id: Conversation ID (used as session_id for grouping)
        question: User question
        answer: Agent answer (if successful)
        error: Error message (if failed)
        **kwargs: Additional metadata
    """
    if not is_mlflow_enabled():
        return
    
    try:
        # Use MLflow tracing if available
        if _mlflow_tracing_available:
            # Ensure we're in an active experiment context
            try:
                current_experiment = mlflow.get_experiment_by_name("ai_banking_llm_calls")
                if current_experiment:
                    mlflow.set_experiment("ai_banking_llm_calls")
            except:
                pass
            
            # Create a trace for the agent run
            trace_name = f"agent_run"
            if conversation_id:
                trace_name = f"{trace_name}_{str(conversation_id)[:8]}"
            
            logger.info(f"Creating MLflow trace for agent_run: {trace_name} for session: {conversation_id}")
            
            # Use MLflow tracing to create a trace
            # In MLflow 3.x, use start_span, in 2.x use trace context manager
            if hasattr(mlflow, 'start_span'):
                # MLflow 3.x style - use start_span to create a trace (top-level span)
                with mlflow.start_span(name=trace_name, attributes={
                    "conversation_id": str(conversation_id) if conversation_id else None,
                    "question": question[:500],
                    "question_length": len(question),
                    "status": "success" if answer else ("error" if error else "pending"),
                    **{k: str(v)[:500] for k, v in kwargs.items() if v is not None}
                }) as span_obj:
                    trace_obj = span_obj  # The span object is our trace_obj
            else:
                # MLflow 2.x style - use trace context manager
                with trace(trace_name, attributes={
                    "conversation_id": str(conversation_id) if conversation_id else None,
                    "question": question[:500],
                    "question_length": len(question),
                    "status": "success" if answer else ("error" if error else "pending"),
                    **{k: str(v)[:500] for k, v in kwargs.items() if v is not None}
                }) as trace_obj:
                    # Set session and user metadata for grouping traces (for sessions view in MLflow UI)
                    # MLflow requires specific metadata keys: mlflow.trace.user and mlflow.trace.session
                    if conversation_id and _mlflow_update_trace_available:
                        try:
                            update_current_trace(
                                metadata={
                                    "mlflow.trace.session": str(conversation_id),
                                    "mlflow.trace.user": "user",  # You can customize this based on your auth
                                }
                            )
                            logger.info(f"Set MLflow trace metadata for agent_run: session={conversation_id}, user=user")
                        except Exception as e:
                            logger.warning(f"Could not set MLflow trace metadata: {e}", exc_info=True)
                    
                    # Add question as input - in MLflow 3.x, set inputs directly on the span
                    if hasattr(trace_obj, 'set_inputs'):
                        trace_obj.set_inputs({"question": question[:1000]})
                    elif hasattr(trace_obj, 'span'):
                        # MLflow 2.x style - use span method
                        with trace_obj.span(name="user_question", span_type=SpanKind.LLM) as span:
                            span.set_inputs({"question": question[:1000]})
                    
                    # Add answer or error as output span
                    if answer:
                        if hasattr(trace_obj, 'set_outputs'):
                            trace_obj.set_outputs({"answer": answer[:2000]})
                            if hasattr(trace_obj, 'set_attribute'):
                                trace_obj.set_attribute("answer_length", len(answer))
                        elif hasattr(trace_obj, 'span'):
                            with trace_obj.span(name="agent_answer", span_type=SpanKind.LLM) as span:
                                span.set_outputs({"answer": answer[:2000]})
                                span.set_attribute("answer_length", len(answer))
                    elif error:
                        if hasattr(trace_obj, 'set_outputs'):
                            trace_obj.set_outputs({"error": error[:1000]})
                            if hasattr(trace_obj, 'set_attribute'):
                                trace_obj.set_attribute("error_type", "agent_error")
                        elif hasattr(trace_obj, 'span'):
                            with trace_obj.span(name="agent_error", span_type=SpanKind.LLM) as span:
                                span.set_outputs({"error": error[:1000]})
                                span.set_attribute("error_type", "agent_error")
                # Trace context ends here, which will automatically log it to MLflow
            
            logger.info(f"MLflow trace completed for agent_run: {trace_name}")
            return
                
        # Fallback to basic run tracking
        with mlflow.start_run(run_name=f"agent_run_{int(time.time())}", nested=True):
            if conversation_id:
                mlflow.set_tag("session_id", str(conversation_id))
                mlflow.log_param("conversation_id", str(conversation_id))
            mlflow.log_param("question", question[:500])
            mlflow.log_param("question_length", len(question))
            if answer:
                mlflow.log_text(answer, "answer.txt")
                mlflow.log_param("answer_length", len(answer))
                mlflow.log_param("status", "success")
            elif error:
                mlflow.log_param("error", error[:500])
                mlflow.log_param("status", "error")
            for key, value in kwargs.items():
                mlflow.log_param(key, str(value)[:500])
                
    except Exception as e:
        logger.error(f"Error logging agent run to MLflow: {e}", exc_info=True)
        # Fallback to basic run tracking
        try:
            with mlflow.start_run(run_name=f"agent_run_{int(time.time())}", nested=True):
                if conversation_id:
                    mlflow.set_tag("session_id", str(conversation_id))
                    mlflow.log_param("conversation_id", str(conversation_id))
                mlflow.log_param("question", question[:500])
                mlflow.log_param("question_length", len(question))
                if answer:
                    mlflow.log_text(answer, "answer.txt")
                    mlflow.log_param("answer_length", len(answer))
                    mlflow.log_param("status", "success")
                elif error:
                    mlflow.log_param("error", error[:500])
                    mlflow.log_param("status", "error")
                for key, value in kwargs.items():
                    mlflow.log_param(key, str(value)[:500])
        except Exception as e2:
            logger.error(f"Error in fallback agent run tracking: {e2}", exc_info=True)
