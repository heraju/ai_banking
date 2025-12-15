"""
Abstract agent service that dynamically discovers and offloads to agents.
No business logic - fully configurable and generic.
"""
import sys
import importlib
import inspect
import logging
import threading
from pathlib import Path
from typing import Optional, Callable, Any
from uuid import UUID

from app.config import settings
from app.services.agent_context import AgentContext

logger = logging.getLogger(__name__)

# Add agents directory to path
agents_path = Path(__file__).parent.parent.parent / "agents"
if str(agents_path) not in sys.path:
    sys.path.insert(0, str(agents_path))

# Agent state - generic, not tied to specific agent
_agent_available = False
_agent_func: Optional[Callable[[str], str]] = None
_agent_initialized = False


def _discover_agent():
    """Dynamically discover and load agent from agents directory"""
    global _agent_available, _agent_func
    
    logger.debug("Starting agent discovery")
    
    # If configured, use specific module and function
    if settings.agent_module and settings.agent_function:
        logger.info(f"Using configured agent: {settings.agent_module}.{settings.agent_function}")
        try:
            agent_module = importlib.import_module(settings.agent_module)
            if hasattr(agent_module, settings.agent_function):
                func = getattr(agent_module, settings.agent_function)
                # Validate it's actually a function, not a class
                if callable(func) and (inspect.isfunction(func) or inspect.ismethod(func)) and not inspect.isclass(func):
                    logger.info(f"Successfully loaded configured agent: {settings.agent_module}.{settings.agent_function}")
                    return func
                else:
                    logger.warning(f"Configured function {settings.agent_function} is not a valid function (type: {type(func)})")
            else:
                logger.warning(f"Configured function {settings.agent_function} not found in {settings.agent_module}")
        except Exception as e:
            logger.error(f"Could not load configured agent: {e}", exc_info=True)
    else:
        logger.debug("No agent configuration found, attempting auto-discovery")
    
    # Otherwise, auto-discover: look for any callable that takes a string and returns a string
    logger.debug(f"Scanning agents directory: {agents_path}")
    agent_files = list(agents_path.glob("*.py"))
    agent_files = [f for f in agent_files if f.name != "__init__.py"]
    
    logger.debug(f"Found {len(agent_files)} agent files: {[f.name for f in agent_files]}")
    
    if not agent_files:
        logger.warning("No agent files found in agents directory")
        return None
    
    # Try each agent file
    for agent_file in agent_files:
        module_name = agent_file.stem
        logger.debug(f"Trying to load agent from module: {module_name}")
        
        try:
            agent_module = importlib.import_module(module_name)
            logger.debug(f"Successfully imported module: {module_name}")
            
            # Look for any callable that matches the expected signature
            # (takes at least one string argument, returns string)
            # Collect all compatible functions first, then select the best one
            compatible_functions = []
            callables_found = []
            
            for attr_name in dir(agent_module):
                if attr_name.startswith('_'):
                    continue
                
                # Skip typing imports (Any, List, Dict, etc.)
                if attr_name in ['Any', 'List', 'Dict', 'Callable', 'Optional', 'Union', 'Tuple']:
                    continue
                
                try:
                    attr = getattr(agent_module, attr_name)
                    
                    # Skip if not callable
                    if not callable(attr):
                        continue
                    
                    # Skip classes and types - we only want functions
                    if inspect.isclass(attr):
                        continue
                    
                    # Skip typing objects (Any, List, Dict, etc.)
                    import typing
                    if isinstance(attr, (typing._GenericAlias, typing._SpecialForm, type(typing.Any))):
                        continue
                    
                    # Must be a function or method
                    if not (inspect.isfunction(attr) or inspect.ismethod(attr)):
                        continue
                    
                    callables_found.append(attr_name)
                    
                    # Check function signature
                    try:
                        sig = inspect.signature(attr)
                        params = list(sig.parameters.values())
                        
                        logger.debug(f"Checking {module_name}.{attr_name} - params: {len(params)}")
                        
                        # Must have at least one parameter
                        if len(params) == 0:
                            logger.debug(f"Skipping {attr_name}: no parameters")
                            continue
                        
                        # First parameter should accept string
                        first_param = params[0]
                        if first_param.annotation == str or first_param.annotation == inspect.Parameter.empty:
                            # Check if function takes exactly one required parameter (the question/message)
                            # This helps identify the main entry point function
                            required_params = [p for p in params if p.default == inspect.Parameter.empty]
                            
                            # Collect functions with exactly 1 required parameter (main entry point candidates)
                            if len(required_params) == 1:
                                # Final validation: must be a function, not a class or type
                                if inspect.isfunction(attr) or inspect.ismethod(attr):
                                    logger.debug(f"Found compatible function candidate: {module_name}.{attr_name}")
                                    compatible_functions.append((attr_name, attr))
                            elif len(required_params) > 1:
                                # Skip functions with multiple required params (like initiate_transfer)
                                logger.debug(f"Skipping {attr_name}: has {len(required_params)} required params, likely a tool function")
                                continue
                            else:
                                logger.debug(f"Skipping {attr_name}: no required params")
                                continue
                        else:
                            logger.debug(f"Skipping {attr_name}: first param type is {first_param.annotation}")
                    except (ValueError, TypeError) as e:
                        logger.debug(f"Could not inspect signature of {attr_name}: {e}")
                        continue
                except Exception as e:
                    logger.debug(f"Error checking attribute {attr_name}: {e}")
                    continue
            
            # Now select the best function from compatible candidates
            # Prefer functions that are NOT tool functions (search_*, initiate_*, etc.)
            if compatible_functions:
                logger.debug(f"Found {len(compatible_functions)} compatible functions: {[name for name, _ in compatible_functions]}")
                
                # Filter out tool functions by name patterns
                tool_patterns = ['search_', 'initiate_', 'get_', 'find_', 'create_', 'update_', 'delete_']
                main_functions = []
                tool_functions = []
                
                for name, func in compatible_functions:
                    is_tool = any(name.lower().startswith(pattern) for pattern in tool_patterns)
                    if is_tool:
                        tool_functions.append((name, func))
                        logger.debug(f"Identified as tool function: {name}")
                    else:
                        main_functions.append((name, func))
                        logger.debug(f"Identified as main function candidate: {name}")
                
                # Prefer main functions over tool functions
                if main_functions:
                    selected_name, selected_func = main_functions[0]
                    logger.info(f"Selected main entry point function: {module_name}.{selected_name}")
                    return selected_func
                elif tool_functions:
                    # Fallback: if only tool functions found, use the first one
                    selected_name, selected_func = tool_functions[0]
                    logger.warning(f"Only tool functions found, using: {module_name}.{selected_name}")
                    return selected_func
            
            logger.debug(f"Module {module_name} has {len(callables_found)} callables but none matched signature: {callables_found}")
            
        except Exception as e:
            logger.warning(f"Could not load agent from {module_name}: {e}", exc_info=True)
            continue
    
    logger.warning("No compatible agent function found in any module")
    return None


def _initialize_agent():
    """Lazy initialization - dynamically discovers and loads agent"""
    global _agent_available, _agent_func, _agent_initialized
    
    if _agent_initialized:
        logger.debug("Agent already initialized, skipping")
        return
    
    logger.info("Initializing agent (lazy initialization)")
    _agent_initialized = True
    
    try:
        # Dynamically discover and load agent
        logger.debug("Starting agent discovery process")
        _agent_func = _discover_agent()
        
        if _agent_func:
            _agent_available = True
            logger.info("Agent loaded successfully and is available")
        else:
            _agent_available = False
            logger.warning("No agent available after discovery")
            
    except Exception as e:
        logger.error(f"Could not initialize agent: {e}", exc_info=True)
        _agent_available = False
        _agent_func = None


def is_agent_available() -> bool:
    """Check if an agent is available and functional"""
    logger.debug("Checking if agent is available")
    _initialize_agent()
    available = _agent_available and _agent_func is not None
    logger.debug(f"Agent available check result: {available}")
    return available


def process_message(
    question: str, 
    conversation_id: Optional[UUID] = None,
    auto_response_service: Optional[Any] = None,
    event_loop: Optional[Any] = None
) -> Optional[str]:
    """
    Process a message using the available agent.
    Abstract interface - just offloads to agent with no business logic.
    
    Args:
        question: User's question/message
        conversation_id: Optional conversation ID for context
        auto_response_service: Optional service instance for tool calls
        event_loop: Optional event loop for async operations
        
    Returns:
        Agent's response, or None if agent is not available
    """
    logger.debug(f"process_message called with question length: {len(question) if question else 0}")
    
    if not is_agent_available():
        logger.warning("Agent not available, cannot process message")
        return None
    
    # Validate that _agent_func is actually a callable function
    if not _agent_func:
        logger.error("_agent_func is None")
        return None
    
    # Check if it's a typing object
    import typing
    if isinstance(_agent_func, (typing._GenericAlias, typing._SpecialForm)):
        logger.error(f"_agent_func is a typing object, not a function: {type(_agent_func)}")
        return None
    
    if not callable(_agent_func):
        logger.error(f"_agent_func is not callable, type: {type(_agent_func)}")
        return None
    
    if inspect.isclass(_agent_func):
        logger.error(f"_agent_func is a class, not a function: {_agent_func}")
        return None
    
    # Must be a function or method
    if not (inspect.isfunction(_agent_func) or inspect.ismethod(_agent_func)):
        logger.error(f"_agent_func is not a function or method, type: {type(_agent_func)}, value: {_agent_func}")
        return None
    
    try:
        logger.info(f"Processing message with agent (length: {len(question)})")
        logger.debug(f"Message preview: {question[:200]}...")
        logger.debug(f"Agent function type: {type(_agent_func)}, name: {getattr(_agent_func, '__name__', 'unknown')}")
        
        # Set conversation context if provided (for tool access)
        # This must be set in the executor thread where the agent runs
        if conversation_id:
            logger.debug(f"Setting conversation context: conversation_id={conversation_id}, service={auto_response_service is not None}, loop={event_loop is not None}")
            logger.debug(f"Thread ID: {threading.get_ident()}")
            with AgentContext(conversation_id, auto_response_service, event_loop):
                # Verify context is set
                from app.services.agent_context import get_conversation_id, get_auto_response_service, get_event_loop
                ctx_id = get_conversation_id()
                ctx_service = get_auto_response_service()
                ctx_loop = get_event_loop()
                logger.debug(f"Context verification: id={ctx_id}, service={ctx_service is not None}, loop={ctx_loop is not None}")
                
                # Simply offload to the agent - let it handle everything
                # Check if agent function accepts conversation_id parameter
                sig = inspect.signature(_agent_func)
                if 'conversation_id' in sig.parameters:
                    response = _agent_func(question, conversation_id=conversation_id)
                else:
                    response = _agent_func(question)
        else:
            # No context, just call the agent
            response = _agent_func(question)
        
        logger.info(f"Agent processing completed, response type: {type(response)}, length: {len(response) if response else 0}")
        logger.debug(f"Response preview: {response[:200] if response else 'None'}...")
        
        return response
    except Exception as e:
        logger.error(f"Error processing message with agent: {e}", exc_info=True)
        return None
