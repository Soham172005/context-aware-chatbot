"""Context-aware chatbot package."""

from .chatbot import Chatbot
from .intent import IntentDetector
from .entity import EntityExtractor
from .context_manager import ContextManager, Message
from .response_generator import ResponseGenerator
from .config import (
    MODEL_NAME,
    EMBEDDING_MODEL,
    INTENTS,
    ENTITY_TYPES,
    MAX_CONTEXT_MESSAGES
)

__version__ = "1.0.0"

__all__ = [
    "Chatbot",
    "IntentDetector",
    "EntityExtractor",
    "ContextManager",
    "Message",
    "ResponseGenerator",
    "MODEL_NAME",
    "EMBEDDING_MODEL",
    "INTENTS",
    "ENTITY_TYPES",
    "MAX_CONTEXT_MESSAGES"
]