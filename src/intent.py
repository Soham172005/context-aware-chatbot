"""Intent detection module - SNIPS NLU Benchmark format."""

from typing import Dict, List, Optional
from .config import INTENTS


class IntentDetector:
    """Detects user intent from input text using SNIPS benchmark intents."""
    
    def __init__(self):
        self.intents = INTENTS
        # SNIPS intent patterns
        self._intent_patterns = {
            "BookRestaurant": [
                "book", "reserve", "reservation", "table", "restaurant",
                "dinner", "lunch", "book a table", "make a reservation"
            ],
            "SearchPlace": [
                "find", "search", "nearest", "near", "restaurant", "place",
                "looking for", "where is", "around here"
            ],
            "GetWeather": [
                "weather", "temperature", "rain", "sunny", "cloudy",
                "forecast", "hot", "cold", "warm", "snow"
            ],
            "PlayMusic": [
                "play some", "put on some", "play the", "play songs",
                "play music", "listen to", "queue up", "playing"
            ],
            "AddToPlaylist": [
                "add to playlist", "add this song", "add this track",
                "add the album", "save to playlist", "put on my playlist",
                "workout playlist", "favorites list", "party playlist"
            ],
            "RateBook": [
                "rate", "stars", "rating", "give", "book", "movie",
                "novel", "score", "out of"
            ],
            "SearchCreativeWork": [
                "find me", "search for", "look for", "show", "tv show",
                "television", "series", "movie", "book", "netflix"
            ],
            "SearchScreeningEvent": [
                "showtimes", "showtime", "movie theater", "playing",
                "showing", "cinema", "theater", "when is", "next showing"
            ]
        }
    
    def detect(self, text: str) -> Dict[str, any]:
        """
        Detect intent from input text.
        
        Args:
            text: User input text
            
        Returns:
            Dictionary with intent and confidence
        """
        text_lower = text.lower()
        scores = {}
        
        for intent, keywords in self._intent_patterns.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            scores[intent] = score
        
        # Find best matching intent
        if max(scores.values()) > 0:
            detected_intent = max(scores, key=scores.get)
            confidence = scores[detected_intent] / sum(scores.values()) if sum(scores.values()) > 0 else 0
        else:
            detected_intent = "GetWeather"  # Default to most common
            confidence = 0.3
        
        return {
            "intent": detected_intent,
            "confidence": confidence,
            "all_scores": scores
        }
    
    def get_response_intent(self, intent: str) -> str:
        """Get appropriate response based on intent."""
        intent_responses = {
            "BookRestaurant": "I'd be happy to help you book a restaurant. Could you tell me the date, time, and party size?",
            "SearchPlace": "Let me search for that place for you. What location or cuisine type are you looking for?",
            "GetWeather": "I'll check the weather for you. Which location and date would you like to know about?",
            "PlayMusic": "Sure! What music would you like to hear? You can specify artist, genre, or album.",
            "AddToPlaylist": "I can add that to a playlist. Which playlist would you like to add it to?",
            "RateBook": "I'd be happy to help you rate that. What rating would you like to give?",
            "SearchCreativeWork": "Let me search for that creative work. What type of media is it?",
            "SearchScreeningEvent": "I'll check the showtimes for you. Which movie and location are you interested in?"
        }
        return intent_responses.get(intent, "How can I assist you?")