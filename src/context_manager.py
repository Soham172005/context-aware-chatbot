"""Context manager for conversation memory."""

from typing import Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
from .config import MAX_CONTEXT_MESSAGES, CONTEXT_WINDOW_SIZE


@dataclass
class Message:
    """Represents a single conversation message."""
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    intent: Optional[str] = None
    entities: Optional[Dict] = None


class ContextManager:
    """Manages conversation history and context."""
    
    def __init__(self, max_messages: int = MAX_CONTEXT_MESSAGES):
        self.max_messages = max_messages
        self.messages: List[Message] = []
        self.session_data: Dict = {}
    
    def add_message(self, role: str, content: str, intent: Optional[str] = None, entities: Optional[Dict] = None):
        """Add a message to the conversation history."""
        message = Message(
            role=role,
            content=content,
            intent=intent,
            entities=entities
        )
        self.messages.append(message)
        
        # Trim old messages if exceeding max
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
    
    def get_recent_messages(self, count: int = CONTEXT_WINDOW_SIZE) -> List[Message]:
        """Get the most recent N messages."""
        return self.messages[-count:] if self.messages else []
    
    def get_context_window(self) -> List[Dict]:
        """Get messages formatted for LLM context."""
        return [
            {"role": m.role, "content": m.content}
            for m in self.get_recent_messages()
        ]
    
    def get_conversation_summary(self) -> str:
        """Get a summary of the conversation."""
        if not self.messages:
            return "No conversation history."
        
        user_msgs = [m.content for m in self.messages if m.role == "user"]
        assistant_msgs = [m.content for m in self.messages if m.role == "assistant"]
        
        return f"Conversation: {len(user_msgs)} user messages, {len(assistant_msgs)} assistant responses"
    
    def clear(self):
        """Clear all conversation history."""
        self.messages.clear()
        self.session_data.clear()
    
    def get_last_intent(self) -> Optional[str]:
        """Get the intent from the last user message."""
        for msg in reversed(self.messages):
            if msg.role == "user" and msg.intent:
                return msg.intent
        return None
    
    def get_last_entities(self) -> Optional[Dict]:
        """Get entities from the last user message."""
        for msg in reversed(self.messages):
            if msg.role == "user" and msg.entities:
                return msg.entities
        return None
    
    def has_topic(self, topic: str) -> bool:
        """Check if a topic was discussed in the conversation."""
        topic_lower = topic.lower()
        for msg in self.messages:
            if topic_lower in msg.content.lower():
                return True
        return False
    
    def get_message_count(self) -> int:
        """Get total number of messages."""
        return len(self.messages)