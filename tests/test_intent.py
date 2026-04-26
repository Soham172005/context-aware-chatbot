"""Tests for intent detection - SNIPS NLU Benchmark format."""

import pytest
from src.intent import IntentDetector


class TestIntentDetector:
    """Test cases for IntentDetector class with SNIPS intents."""
    
    @pytest.fixture
    def detector(self):
        """Create detector instance for testing."""
        return IntentDetector()
    
    def test_book_restaurant_intent(self, detector):
        """Test detection of BookRestaurant intent."""
        result = detector.detect("I want to book a table for 2 people")
        assert result["intent"] == "BookRestaurant"
        assert result["confidence"] > 0
    
    def test_search_place_intent(self, detector):
        """Test detection of SearchPlace intent."""
        result = detector.detect("find me a chinese restaurant")
        assert result["intent"] == "SearchPlace"
        assert result["confidence"] > 0
    
    def test_get_weather_intent(self, detector):
        """Test detection of GetWeather intent."""
        result = detector.detect("what's the weather like today")
        assert result["intent"] == "GetWeather"
        assert result["confidence"] > 0
    
    def test_play_music_intent(self, detector):
        """Test detection of PlayMusic intent."""
        result = detector.detect("play some jazz music")
        assert result["intent"] == "PlayMusic"
        assert result["confidence"] > 0
    
    def test_add_to_playlist_intent(self, detector):
        """Test detection of AddToPlaylist intent."""
        result = detector.detect("add this song to my playlist")
        assert result["intent"] == "AddToPlaylist"
        assert result["confidence"] > 0
    
    def test_rate_book_intent(self, detector):
        """Test detection of RateBook intent."""
        result = detector.detect("rate this book 5 stars")
        assert result["intent"] == "RateBook"
        assert result["confidence"] > 0
    
    def test_search_creative_work_intent(self, detector):
        """Test detection of SearchCreativeWork intent."""
        result = detector.detect("find me the I, Robot television show")
        assert result["intent"] == "SearchCreativeWork"
        assert result["confidence"] > 0
    
    def test_search_screening_event_intent(self, detector):
        """Test detection of SearchScreeningEvent intent."""
        result = detector.detect("check the showtimes for wonder woman")
        assert result["intent"] == "SearchScreeningEvent"
        assert result["confidence"] > 0
    
    def test_empty_input(self, detector):
        """Test handling of empty input."""
        result = detector.detect("")
        assert result["intent"] == "GetWeather"  # Default intent
        assert result["confidence"] == 0.3
    
    def test_response_intent(self, detector):
        """Test response generation by intent."""
        response = detector.get_response_intent("BookRestaurant")
        assert "book" in response.lower() or "restaurant" in response.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])