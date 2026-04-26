"""Response generator module - SNIPS NLU Benchmark format."""

from typing import Dict, Optional, List
from .config import DEFAULT_RESPONSE, FALLBACK_RESPONSE


class ResponseGenerator:
    """Generates contextual responses based on SNIPS intents and entities."""
    
    def __init__(self):
        self._templates = self._load_templates()
    
    def _load_templates(self) -> Dict[str, List[str]]:
        """Load response templates by SNIPS intent."""
        return {
            "BookRestaurant": [
                "I'd be happy to help you book a restaurant.",
                "Let me help you with that reservation.",
                "I can book a table for you."
            ],
            "SearchPlace": [
                "Let me search for that place for you.",
                "I'll find what you're looking for.",
                "Searching now for the best options."
            ],
            "GetWeather": [
                "I'll check the weather for you.",
                "Let me get that weather information.",
                "Here's the weather forecast."
            ],
            "PlayMusic": [
                "Playing that music for you now.",
                "I'll queue up some music.",
                "Setting up your music."
            ],
            "AddToPlaylist": [
                "Adding that to your playlist.",
                "I'll save it to your playlist.",
                "Done! Added to your playlist."
            ],
            "RateBook": [
                "I've recorded your rating.",
                "Rating saved successfully.",
                "Your rating has been noted."
            ],
            "SearchCreativeWork": [
                "Let me search for that for you.",
                "I'll find that creative work.",
                "Searching now."
            ],
            "SearchScreeningEvent": [
                "Let me check the showtimes for you.",
                "I'll find the screening times.",
                "Looking up the showtimes."
            ]
        }
    
    def generate(
        self,
        intent: str,
        entities: Optional[Dict] = None,
        context: Optional[str] = None
    ) -> str:
        """
        Generate a response based on intent and context.
        
        Args:
            intent: Detected user intent
            entities: Extracted entities
            context: Previous conversation context
            
        Returns:
            Generated response string
        """
        templates = self._templates.get(intent, [DEFAULT_RESPONSE])
        
        # Start with intent-based response
        response = templates[0]
        
        # Add entity information if available
        if entities:
            entity_info = self._format_entities(entities)
            if entity_info:
                response += f" {entity_info}"
        
        # Add context-aware continuation
        if context:
            response += f" {self._get_continuation(context)}"
        
        return response
    
    def _format_entities(self, entities: Dict) -> str:
        """Format extracted entities for response."""
        if not entities:
            return ""
        
        formatted = []
        for entity_type, matches in entities.items():
            if matches:
                values = [m["text"] for m in matches]
                formatted.append(f"({entity_type}: {', '.join(values)})")
        
        return " ".join(formatted) if formatted else ""
    
    def _get_continuation(self, context: str) -> str:
        """Get context-aware continuation."""
        continuations = {
            "BookRestaurant": "Would you like me to confirm the reservation?",
            "SearchPlace": "Would you like more details about any of these?",
            "GetWeather": "Is there anything else you'd like to know?",
            "PlayMusic": "Would you like to play something else?",
            "AddToPlaylist": "Want me to add anything else?",
            "RateBook": "Would you like to rate anything else?",
            "SearchCreativeWork": "Can I help you find something else?",
            "SearchScreeningEvent": "Would you like to book tickets?"
        }
        return continuations.get(context, "")
    
    def get_fallback(self) -> str:
        """Get fallback response for unrecognized input."""
        return FALLBACK_RESPONSE
    
    def get_default(self) -> str:
        """Get default response."""
        return DEFAULT_RESPONSE