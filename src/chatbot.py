"""Main chatbot pipeline that connects all components."""

from typing import Dict, Optional, List
from .intent import IntentDetector
from .entity import EntityExtractor
from .context_manager import ContextManager
from .response_generator import ResponseGenerator
from .preprocessing import preprocess
from .config import MODEL_NAME

# ML-based classifiers
from .intent_classifier import IntentClassifier
from .entity_classifier import EntityClassifier


class Chatbot:
    """Main chatbot that orchestrates all components."""
    
    def __init__(self, use_ml: bool = True):
        """
        Initialize chatbot.
        
        Args:
            use_ml: If True, use ML-based classifiers. If False, use rule-based.
        """
        self.use_ml = use_ml
        
        # Initialize ML classifiers
        if use_ml:
            self.intent_classifier = IntentClassifier()
            self.entity_classifier = EntityClassifier()
            self._load_ml_models()
        else:
            self.intent_classifier = None
            self.entity_classifier = None
        
        # Initialize rule-based components (for fallback/context)
        self.intent_detector = IntentDetector()
        self.entity_extractor = EntityExtractor()
        self.context_manager = ContextManager()
        self.response_generator = ResponseGenerator()
        
        # Chatbot metadata
        self.name = "Context-Aware Chatbot"
        self.version = "2.0.0"  # ML-enabled version
    
    def _load_ml_models(self):
        """Load trained ML models."""
        self.intent_classifier.load()
        self.entity_classifier.load()
    
    def train_ml_models(self) -> Dict:
        """
        Train ML models on SNIPS dataset.
        
        Returns:
            Dictionary with training metrics
        """
        if not self.use_ml:
            return {"error": "ML disabled"}
        
        print("\n" + "="*50)
        print("Training ML Models on SNIPS Dataset")
        print("="*50)
        
        # Train intent classifier
        print("\n[1/2] Training Intent Classifier...")
        intent_metrics = self.intent_classifier.train()
        
        # Train entity classifier
        print("\n[2/2] Training Entity Classifier...")
        entity_metrics = self.entity_classifier.train()
        
        return {
            "intent": intent_metrics,
            "entity": entity_metrics
        }
    
    def process(self, user_input: str) -> Dict[str, any]:
        """
        Process user input through the full pipeline.
        
        Args:
            user_input: Raw user input text
            
        Returns:
            Dictionary containing response and metadata
        """
        # Preprocess input
        cleaned_input = preprocess(user_input)
        
        # Detect intent - prefer ML if available
        if self.use_ml and self.intent_classifier and self.intent_classifier.is_trained:
            intent_result = self.intent_classifier.predict(cleaned_input)
            intent = intent_result["intent"]
            confidence = intent_result["confidence"]
        else:
            intent_result = self.intent_detector.detect(cleaned_input)
            intent = intent_result["intent"]
            confidence = intent_result["confidence"]
        
        # Extract entities - prefer ML if available
        if self.use_ml and self.entity_classifier and self.entity_classifier.is_trained:
            entities = self.entity_classifier.extract(cleaned_input)
        else:
            entities = self.entity_extractor.extract(cleaned_input)
        
        # Get context from conversation history
        context = self.context_manager.get_last_intent()
        
        # Generate response
        response = self.response_generator.generate(
            intent=intent,
            entities=entities,
            context=context
        )
        
        # Add message to context
        self.context_manager.add_message(
            role="user",
            content=cleaned_input,
            intent=intent,
            entities=entities
        )
        self.context_manager.add_message(
            role="assistant",
            content=response,
            intent=intent
        )
        
        return {
            "response": response,
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "context_used": context is not None
        }
    
    def reset(self):
        """Reset the chatbot state."""
        self.context_manager.clear()
    
    def get_conversation_history(self) -> List[Dict]:
        """Get full conversation history."""
        return [
            {
                "role": m.role,
                "content": m.content,
                "intent": m.intent,
                "timestamp": m.timestamp.isoformat()
            }
            for m in self.context_manager.messages
        ]
    
    def get_status(self) -> Dict[str, any]:
        """Get chatbot status information."""
        return {
            "name": self.name,
            "version": self.version,
            "message_count": self.context_manager.get_message_count(),
            "model": MODEL_NAME
        }