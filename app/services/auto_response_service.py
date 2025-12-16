from sqlalchemy.ext.asyncio import AsyncSession
from typing import Optional, List, Dict, Any
from uuid import UUID
import asyncio
import logging
import time
import json
from sqlalchemy import select

from app.repositories.message_repository import MessageRepository
from app.repositories.conversation_repository import ConversationRepository
from app.schemas.message import MessageCreate, MessageResponse
from app.services.agent_service import is_agent_available, process_message
from app.models.message import Message

logger = logging.getLogger(__name__)


class AutoResponseService:
    """Service to automatically respond to messages"""
    
    def __init__(self, session: AsyncSession):
        self.session = session
        self.message_repository = MessageRepository(session)
        self.conversation_repository = ConversationRepository(session)
    
    async def process_and_respond(
        self,
        message_id: UUID,
        conversation_id: UUID
    ) -> Optional[MessageResponse]:
        """
        Process a received message and generate an automatic response.
        
        This is called after a new message is created. It will:
        1. Check if the message is from a user (not assistant/system)
        2. Generate an appropriate response
        3. Create and return the response message
        """
        logger.info(f"Processing message {message_id} for conversation {conversation_id}")
        
        # Get the message that was just created
        message = await self.message_repository.get_by_id(message_id)
        if not message:
            logger.warning(f"Message {message_id} not found")
            return None
        
        logger.debug(f"Retrieved message: role={message.role}, type={message.type}, has_text={bool(message.message)}")
        
        # Check if this is a tool_call response from the client
        if (message.role == 'user' and 
            message.tool_descriptor and 
            message.tool_descriptor.get("tool_call_id")):
            logger.info(f"Detected tool_call response for tool_call_id: {message.tool_descriptor.get('tool_call_id')}")
            # This is a tool_call response - re-run the agent with the results
            return await self._process_tool_call_response(message, conversation_id)
        
        # Only respond to regular user messages
        if message.role not in ['user']:
            logger.debug(f"Skipping response for message with role={message.role} (only responding to 'user' messages)")
            return None
        
        # Get conversation history for context (last 10 messages)
        from app.schemas.message import MessageFilter
        filters = MessageFilter(conversation_id=conversation_id)
        all_messages = await self.message_repository.list(filters)
        recent_messages = all_messages[-10:] if len(all_messages) > 10 else all_messages
        
        logger.debug(f"Retrieved {len(all_messages)} total messages, using {len(recent_messages)} recent messages for context")
        
        # Generate a response based on the message and context
        logger.info(f"Generating response for message: {message.message[:100] if message.message else '[No text]'}...")
        response_text = await self._generate_response(
            message.message or "",
            conversation_history=recent_messages,
            conversation_id=conversation_id
        )
        
        # If response_text is None, it means a client tool is pending - don't send response yet
        if response_text is None:
            logger.info("Response is None (client tool pending), not sending response message")
            return None
        
        logger.info(f"Generated response text (length: {len(response_text)}): {response_text[:100]}...")
        
        # Create the response message
        response_data = MessageCreate(
            conversation_id=conversation_id,
            message=response_text,
            role="assistant",
            type="text"
        )
        
        logger.debug(f"Creating response message in conversation {conversation_id}")
        response_message = await self.message_repository.create(response_data)
        logger.info(f"Auto-response created: {response_message.id} in conversation {conversation_id}")
        return MessageResponse.model_validate(response_message)
    
    async def _generate_response(
        self, 
        user_message: str,
        conversation_history: Optional[List] = None,
        conversation_id: Optional[UUID] = None
    ) -> str:
        """
        Generate an automatic response to the user's message using the agent.
        
        Falls back to simple rule-based responses if the agent is not available.
        """
        logger.debug(f"_generate_response called with message length: {len(user_message) if user_message else 0}")
        logger.debug(f"Conversation history provided: {conversation_history is not None}, length: {len(conversation_history) if conversation_history else 0}")
        
        if not user_message:
            logger.debug("Empty user message, returning default response")
            return "I received your message. How can I help you today?"
        
        # Check if agent is available
        logger.debug("Checking if agent is available...")
        agent_available = is_agent_available()
        logger.info(f"Agent available: {agent_available}")
        
        if agent_available:
            try:
                logger.debug("Building context message from conversation history")
                # Build context from conversation history if available
                context_message = user_message
                if conversation_history:
                    # Include recent conversation context
                    context_parts = []
                    for msg in conversation_history[-5:]:  # Last 5 messages for context
                        # Skip tool_call messages (type='tool_call', role='assistant')
                        # These are internal messages that shouldn't be shown to the agent
                        if msg.type == "tool_call" and msg.role == "assistant":
                            continue
                        
                        role_prefix = "User" if msg.role == "user" else "Assistant"
                        msg_text = msg.message or "[No text]"
                        
                        # If this is a tool_call response, include the results explicitly
                        if (msg.role == "user" and 
                            msg.tool_descriptor and 
                            msg.tool_descriptor.get("tool_call_id")):
                            function_name = msg.tool_descriptor.get("function_name", "unknown")
                            results = msg.tool_descriptor.get("results")
                            if results:
                                results_text = json.dumps(results, indent=2) if isinstance(results, (list, dict)) else str(results)
                                msg_text = f"[Tool Call Response for {function_name}]\nResults: {results_text}"
                            else:
                                # Try to parse from message text
                                try:
                                    results = json.loads(msg.message or "[]")
                                    results_text = json.dumps(results, indent=2) if isinstance(results, (list, dict)) else str(results)
                                    msg_text = f"[Tool Call Response for {function_name}]\nResults: {results_text}"
                                except:
                                    msg_text = f"[Tool Call Response for {function_name}]\n{msg.message or '[No results]'}"
                        
                        context_parts.append(f"{role_prefix}: {msg_text}")
                    
                    if context_parts:
                        context = "\n".join(context_parts)
                        context_message = f"Conversation history:\n{context}\n\nCurrent question: {user_message}"
                        logger.debug(f"Built context message with {len(context_parts)} previous messages")
                    else:
                        logger.debug("No context parts to include")
                else:
                    logger.debug("No conversation history provided, using message as-is")
                
                logger.info(f"Calling agent with message (length: {len(context_message)})")
                logger.debug(f"Context message preview: {context_message[:200]}...")
                
                # Run the agent in a thread pool to avoid blocking
                # Pass conversation_id, service, and event loop so tools can access them
                loop = asyncio.get_event_loop()
                logger.debug("Running agent in executor...")
                logger.debug(f"Passing context to agent: conversation_id={conversation_id}, service={self}, loop={loop}")
                
                # Pass context directly to process_message (thread-local won't work across threads)
                # Also pass conversation_id for MLflow tracking
                response = await loop.run_in_executor(
                    None,
                    process_message,
                    context_message,
                    conversation_id,
                    self,  # auto_response_service
                    loop   # event_loop
                )
                
                logger.debug(f"Agent executor completed, response type: {type(response)}, is None: {response is None}")
                
                if response:
                    logger.info(f"Agent response generated successfully (length: {len(response)})")
                    logger.debug(f"Agent response preview: {response[:200]}...")
                    return response
                elif response is None:
                    # None means client tool is pending - don't generate fallback, wait for client response
                    logger.info("Agent returned None (client tool pending), waiting for client response")
                    return None
                else:
                    logger.warning("Agent returned empty response, falling back to rule-based response")
                    return self._generate_fallback_response(user_message)
            except Exception as e:
                logger.error(f"Error using agent: {e}", exc_info=True)
                # Fall back to rule-based responses
                logger.info("Falling back to rule-based response due to agent error")
                return self._generate_fallback_response(user_message)
        else:
            # Fall back to rule-based responses if agent not available
            logger.info("Agent not available, using fallback rule-based responses")
            return self._generate_fallback_response(user_message)
    
    def _generate_fallback_response(self, user_message: str) -> str:
        """Fallback rule-based response generator"""
        logger.debug(f"Generating fallback response for message: {user_message[:100]}...")
        user_message_lower = user_message.lower()
        
        # Simple rule-based responses
        if any(word in user_message_lower for word in ['hello', 'hi', 'hey']):
            logger.debug("Matched greeting pattern")
            return "Hello! I'm here to help you with your banking needs. What would you like to know?"
        
        if any(word in user_message_lower for word in ['help', 'support', 'assist']):
            logger.debug("Matched help pattern")
            return "I'd be happy to help! I can assist you with account inquiries, transactions, and general banking questions. What do you need help with?"
        
        if any(word in user_message_lower for word in ['balance', 'account', 'money']):
            logger.debug("Matched account/balance pattern")
            return "I can help you with account information. For security reasons, please use our secure banking portal or contact customer service for detailed account information."
        
        if any(word in user_message_lower for word in ['transfer', 'send', 'pay']):
            logger.debug("Matched transfer pattern")
            return "I can help you with transfers. Would you like to transfer money to another account? Please provide the recipient details and amount."
        
        if any(word in user_message_lower for word in ['thank', 'thanks']):
            logger.debug("Matched thanks pattern")
            return "You're welcome! Is there anything else I can help you with?"
        
        # Default response
        logger.debug("No pattern matched, using default response")
        return f"I understand you're asking about: '{user_message}'. Let me help you with that. Could you provide more details?"
    
    async def _process_tool_call_response(
        self,
        tool_response_message,
        conversation_id: UUID
    ) -> Optional[MessageResponse]:
        """
        Process a tool_call response from the client and re-run the agent.
        The agent will see the tool results in the conversation history.
        
        Args:
            tool_response_message: The message containing tool_call results
            conversation_id: The conversation ID
        
        Returns:
            Agent's response message, or None
        """
        tool_call_id = tool_response_message.tool_descriptor.get('tool_call_id')
        function_name = tool_response_message.tool_descriptor.get('function_name')
        results = tool_response_message.tool_descriptor.get('results')
        
        logger.info(f"Processing tool_call response for tool_call_id: {tool_call_id}, function: {function_name}")
        
        # Clear the pending tool call from tracking
        try:
            from agents.money_transfer_agent import clear_pending_tool_call
            clear_pending_tool_call(conversation_id, function_name, tool_response_message.tool_descriptor.get('parameters', {}))
        except ImportError:
            logger.debug("Could not import clear_pending_tool_call")
        except Exception as e:
            logger.warning(f"Error clearing pending tool call: {e}")
        
        # Get conversation history including the tool_call response
        from app.schemas.message import MessageFilter
        filters = MessageFilter(conversation_id=conversation_id)
        all_messages = await self.message_repository.list(filters)
        # Filter out tool_call messages (they're internal, shouldn't be shown to agent)
        filtered_messages = [msg for msg in all_messages if not (msg.type == "tool_call" and msg.role == "assistant")]
        recent_messages = filtered_messages[-10:] if len(filtered_messages) > 10 else filtered_messages
        
        logger.debug(f"Retrieved {len(all_messages)} total messages, {len(filtered_messages)} after filtering tool_call messages")
        
        # Build context message that includes the tool results
        # Format the tool results in a way the agent can understand
        if results:
            results_text = json.dumps(results, indent=2) if isinstance(results, (list, dict)) else str(results)
            context_message = f"The tool_call for {function_name} has completed. Results: {results_text}\n\nPlease continue processing with these results."
        else:
            # Try to parse from message text
            try:
                results = json.loads(tool_response_message.message or "[]")
                results_text = json.dumps(results, indent=2) if isinstance(results, (list, dict)) else str(results)
                context_message = f"The tool_call for {function_name} has completed. Results: {results_text}\n\nPlease continue processing with these results."
            except:
                context_message = f"The tool_call for {function_name} has completed. Please check the conversation history for the results and continue processing."
        
        logger.debug(f"Context message for tool_call response: {context_message[:200]}...")
        
        # Generate response using the agent with the tool results in context
        response_text = await self._generate_response(
            context_message,
            conversation_history=recent_messages,
            conversation_id=conversation_id
        )
        
        # If response_text is None, it means another client tool is pending - don't send response yet
        if response_text is None:
            logger.info("Response is None (client tool pending after tool_call response), not sending response message")
            return None
        
        if not response_text:
            logger.warning("No response generated for tool_call response")
            return None
        
        logger.info(f"Generated response for tool_call response (length: {len(response_text)})")
        
        # Create the response message
        response_data = MessageCreate(
            conversation_id=conversation_id,
            message=response_text,
            role="assistant",
            type="text"
        )
        
        response_message = await self.message_repository.create(response_data)
        logger.info(f"Auto-response created for tool_call response: {response_message.id}")
        return MessageResponse.model_validate(response_message)
    
    async def send_tool_call_message(
        self,
        conversation_id: UUID,
        function_name: str,
        parameters: Dict[str, Any]
    ) -> UUID:
        """
        Send a tool_call message to the client (non-blocking).
        The client will execute the function and send results back.
        When the response is received, the agent will be re-invoked.
        
        Args:
            conversation_id: The conversation ID
            function_name: Name of the function to call on the client
            parameters: Parameters to pass to the function
        
        Returns:
            The tool_call message ID
        """
        logger.info(f"Sending tool_call message for {function_name} in conversation {conversation_id}")
        
        try:
            # Create tool_call message
            tool_call_data = MessageCreate(
                conversation_id=conversation_id,
                message=f"Please execute {function_name} with parameters: {json.dumps(parameters)}",
                role="assistant",
                type="tool_call",
                tool_descriptor={
                    "function_name": function_name,
                    "parameters": parameters,
                    "client_side": True
                }
            )
            
            tool_call_message = await self.message_repository.create(tool_call_data)
            tool_call_id = tool_call_message.id
            
            logger.info(f"Created tool_call message {tool_call_id} for {function_name}")
            return tool_call_id
            
        except Exception as e:
            logger.error(f"Error in send_tool_call_message: {e}", exc_info=True)
            raise
