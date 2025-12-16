"""
Custom ReAct agent that supports client-side tools.
When a client tool is called, the agent pauses and waits for the client response.
"""
import dspy
import logging
from typing import List, Callable, Any, Dict, Optional
from uuid import UUID

logger = logging.getLogger(__name__)


class ClientToolPendingException(BaseException):
    """
    Exception raised when a client-side tool is called.
    This pauses the agent execution until the client responds.
    
    Using BaseException instead of Exception so it's harder to catch accidentally.
    """
    def __init__(self, tool_call_id: str, function_name: str, parameters: Dict[str, Any]):
        self.tool_call_id = tool_call_id
        self.function_name = function_name
        self.parameters = parameters
        super().__init__(f"Client tool call pending: {function_name} (tool_call_id: {tool_call_id})")


class ClientReAct(dspy.ReAct):
    """
    Extended ReAct agent that supports client-side tools.
    
    Client tools are functions that:
    1. Send a request to the client (non-blocking)
    2. Raise ClientToolPendingException to pause agent execution
    3. Agent resumes when client sends results back
    """
    
    def __init__(self, signature, tools: List[Callable] = None, client_tools: List[Callable] = None, **kwargs):
        """
        Initialize ClientReAct agent.
        
        Args:
            signature: DSPy signature for the agent
            tools: List of regular (server-side) tools
            client_tools: List of client-side tools (these will pause execution)
            **kwargs: Additional arguments passed to dspy.ReAct
        """
        # Separate client tools from regular tools
        all_tools = []
        self._client_tool_names = set()
        
        if tools:
            all_tools.extend(tools)
        
        if client_tools:
            # Wrap client tools to detect when they're called
            wrapped_client_tools = []
            for tool in client_tools:
                wrapped_tool = self._wrap_client_tool(tool)
                wrapped_client_tools.append(wrapped_tool)
                self._client_tool_names.add(tool.__name__)
            all_tools.extend(wrapped_client_tools)
        
        # Initialize parent ReAct with all tools
        super().__init__(signature, tools=all_tools, **kwargs)
        
        logger.info(f"ClientReAct initialized with {len(tools or [])} regular tools and {len(client_tools or [])} client tools")
    
    def _wrap_client_tool(self, tool: Callable) -> Callable:
        """
        Wrap a client tool to preserve metadata and ensure exceptions propagate correctly.
        The tool itself is responsible for raising ClientToolPendingException.
        
        Args:
            tool: The original client tool function
            
        Returns:
            Wrapped function that ensures ClientToolPendingException propagates correctly
        """
        def wrapped_tool(*args, **kwargs):
            logger.info(f"Client tool {tool.__name__} called with args={args}, kwargs={kwargs}")
            try:
                # Call the original tool - it will raise ClientToolPendingException if needed
                result = tool(*args, **kwargs)
                # If we get here, the tool returned a value (shouldn't happen for client tools)
                logger.warning(f"Client tool {tool.__name__} returned a value instead of raising ClientToolPendingException: {result}")
                # For client tools, we should always raise an exception
                # If the tool didn't raise, something went wrong - raise it now
                raise ClientToolPendingException(
                    tool_call_id="no_tool_call_id",
                    function_name=tool.__name__,
                    parameters=kwargs if kwargs else (dict(zip(tool.__code__.co_varnames[:tool.__code__.co_argcount], args)) if args else {})
                )
            except ClientToolPendingException as e:
                # Re-raise to ensure it propagates
                logger.info(f"Client tool {tool.__name__} raised ClientToolPendingException, propagating")
                raise
            except Exception as e:
                # Wrap other exceptions to ensure they don't get caught as tool failures
                logger.error(f"Client tool {tool.__name__} raised unexpected exception: {e}", exc_info=True)
                # For client tools, we should raise ClientToolPendingException even on errors
                # This prevents the agent from retrying
                raise ClientToolPendingException(
                    tool_call_id="error",
                    function_name=tool.__name__,
                    parameters=kwargs if kwargs else (dict(zip(tool.__code__.co_varnames[:tool.__code__.co_argcount], args)) if args else {})
                ) from e
        
        # Preserve function metadata
        wrapped_tool.__name__ = tool.__name__
        wrapped_tool.__doc__ = tool.__doc__
        wrapped_tool.__annotations__ = tool.__annotations__
        
        return wrapped_tool
    
    def forward(self, **kwargs) -> Any:
        """
        Override forward to catch ClientToolPendingException and stop execution.
        This is called by DSPy's ReAct agent during execution.
        """
        try:
            # Call parent forward method
            result = super().forward(**kwargs)
            return result
        except ClientToolPendingException as e:
            # Client tool was called - pause execution immediately
            # Re-raise to propagate up (BaseException won't be caught by normal Exception handlers)
            logger.info(f"Client tool call pending in forward: {e.function_name}, stopping agent execution")
            raise
        except Exception as e:
            # Check if it's a client tool exception wrapped in another exception
            if isinstance(e.__cause__, ClientToolPendingException):
                client_ex = e.__cause__
                logger.info(f"Client tool call pending (wrapped in forward): {client_ex.function_name}, stopping agent execution")
                raise client_ex  # Re-raise the original exception
            # Re-raise other exceptions
            raise
    
    def __call__(self, **kwargs) -> Any:
        """
        Execute the agent with support for client tool pausing.
        
        If a client tool is called and raises ClientToolPendingException,
        the execution is paused and None is returned.
        The agent should be re-invoked when the client responds.
        """
        try:
            # Call parent ReAct agent (which will call forward)
            result = super().__call__(**kwargs)
            return result
        except ClientToolPendingException as e:
            # Client tool was called - pause execution
            logger.info(f"Client tool call pending: {e.function_name}, pausing agent execution")
            # Return None to signal that execution is paused
            # The agent will be re-invoked when client responds
            return None
        except Exception as e:
            # Check if it's a client tool exception wrapped in another exception
            if isinstance(e.__cause__, ClientToolPendingException):
                client_ex = e.__cause__
                logger.info(f"Client tool call pending (wrapped): {client_ex.function_name}, pausing agent execution")
                return None
            # Re-raise other exceptions
            raise
