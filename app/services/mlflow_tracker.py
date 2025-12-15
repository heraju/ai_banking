"""
MLflow tracking service for LLM observability.
Tracks LLM calls, prompts, responses, token usage, and latency.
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
    Context manager to track an LLM call.
    
    Usage:
        with track_llm_call(conversation_id=conv_id, user_message=msg):
            result = agent(question=msg)
    
    Args:
        conversation_id: Optional conversation ID
        user_message: Optional user message/input
        agent_name: Optional agent name
        **kwargs: Additional metadata to log
    """
    if not is_mlflow_enabled():
        yield
        return
    
    start_time = time.time()
    run_id = None
    
    try:
        # Start MLflow run
        with mlflow.start_run(run_name=f"llm_call_{int(start_time)}", nested=True) as run:
            run_id = run.info.run_id
            
            # Log input parameters
            if conversation_id:
                mlflow.log_param("conversation_id", str(conversation_id))
            if user_message:
                mlflow.log_param("user_message", user_message[:500])  # Truncate for display
                mlflow.log_param("user_message_length", len(user_message))
            if agent_name:
                mlflow.log_param("agent_name", agent_name)
            
            # Log additional metadata
            for key, value in kwargs.items():
                if value is not None:
                    mlflow.log_param(key, str(value)[:500])  # Truncate long values
            
            # Log timestamp
            mlflow.log_param("timestamp", start_time)
            
            yield run
            
            # Calculate latency
            latency = time.time() - start_time
            mlflow.log_metric("latency_seconds", latency)
            
            logger.debug(f"MLflow tracked LLM call: run_id={run_id}, latency={latency:.2f}s")
            
    except Exception as e:
        logger.error(f"Error tracking LLM call in MLflow: {e}", exc_info=True)
        # Still yield to allow execution to continue
        yield None


def log_llm_prompt(prompt: str, role: str = "user", **kwargs):
    """
    Log an LLM prompt.
    
    Args:
        prompt: The prompt text
        role: Role of the prompt (user, assistant, system)
        **kwargs: Additional metadata
    """
    if not is_mlflow_enabled():
        return
    
    try:
        mlflow.log_text(prompt, f"prompt_{role}.txt")
        mlflow.log_param(f"prompt_{role}_length", len(prompt))
        
        for key, value in kwargs.items():
            mlflow.log_param(f"prompt_{role}_{key}", str(value)[:500])
            
    except Exception as e:
        logger.error(f"Error logging LLM prompt to MLflow: {e}", exc_info=True)


def log_llm_response(
    response: str,
    token_count: Optional[int] = None,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    model: Optional[str] = None,
    **kwargs
):
    """
    Log an LLM response.
    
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
        mlflow.log_text(response, "response.txt")
        mlflow.log_param("response_length", len(response))
        
        if token_count is not None:
            mlflow.log_metric("total_tokens", token_count)
        if input_tokens is not None:
            mlflow.log_metric("input_tokens", input_tokens)
        if output_tokens is not None:
            mlflow.log_metric("output_tokens", output_tokens)
        if model:
            mlflow.log_param("model", model)
        
        for key, value in kwargs.items():
            mlflow.log_param(f"response_{key}", str(value)[:500])
            
    except Exception as e:
        logger.error(f"Error logging LLM response to MLflow: {e}", exc_info=True)


def log_tool_call(function_name: str, parameters: Dict[str, Any], result: Any = None, **kwargs):
    """
    Log a tool call.
    
    Args:
        function_name: Name of the tool function
        parameters: Tool parameters
        result: Tool result (if available)
        **kwargs: Additional metadata
    """
    if not is_mlflow_enabled():
        return
    
    try:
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
    Log a complete agent run.
    
    Args:
        conversation_id: Conversation ID
        question: User question
        answer: Agent answer (if successful)
        error: Error message (if failed)
        **kwargs: Additional metadata
    """
    if not is_mlflow_enabled():
        return
    
    try:
        with mlflow.start_run(run_name=f"agent_run_{int(time.time())}", nested=True):
            if conversation_id:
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
