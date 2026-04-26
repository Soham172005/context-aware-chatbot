"""Tests for entity extraction - SNIPS NLU Benchmark format."""

import pytest
from src.entity import EntityExtractor


class TestEntityExtractor:
    """Test cases for EntityExtractor class with SNIPS entities."""
    
    @pytest.fixture
    def extractor(self):
        """Create extractor instance for testing."""
        return EntityExtractor()
    
    def test_party_size_extraction(self, extractor):
        """Test extraction of party_size entities."""
        result = extractor.extract("book a table for 2 people")
        assert "party_size" in result
        assert len(result["party_size"]) > 0
    
    def test_time_extraction(self, extractor):
        """Test extraction of time entities."""
        result = extractor.extract("book a table at 7pm")
        assert "time" in result
        assert len(result["time"]) > 0
    
    def test_cuisine_extraction(self, extractor):
        """Test extraction of cuisine entities."""
        result = extractor.extract("find an italian restaurant")
        assert "cuisine" in result
        assert len(result["cuisine"]) > 0
    
    def test_date_extraction(self, extractor):
        """Test extraction of date entities."""
        result = extractor.extract("weather for tomorrow")
        assert "date" in result
        assert len(result["date"]) > 0
    
    def test_location_extraction(self, extractor):
        """Test extraction of location entities."""
        result = extractor.extract("weather in new york")
        assert "location" in result
        assert len(result["location"]) > 0
    
    def test_genre_extraction(self, extractor):
        """Test extraction of genre entities."""
        result = extractor.extract("play some jazz music")
        assert "genre" in result
        assert len(result["genre"]) > 0
    
    def test_artist_extraction(self, extractor):
        """Test extraction of artist entities."""
        result = extractor.extract("play songs by coldplay")
        assert "artist" in result
        assert len(result["artist"]) > 0
    
    def test_rating_value_extraction(self, extractor):
        """Test extraction of rating_value entities."""
        result = extractor.extract("rate this 5 stars")
        assert "rating_value" in result
        assert len(result["rating_value"]) > 0
    
    def test_no_entities(self, extractor):
        """Test handling of text with no entities."""
        result = extractor.extract("hello world")
        # Should return empty entity lists
        assert all(not matches for matches in result.values())
    
    def test_unique_entities(self, extractor):
        """Test getting unique entities."""
        result = extractor.get_unique_entities("book a table for 2 at 7pm")
        assert len(result) > 0
    
    def test_format_entities(self, extractor):
        """Test entity formatting."""
        entities = {"party_size": [{"text": "2", "start": 18, "end": 19}]}
        formatted = extractor.format_entities(entities)
        assert "party_size" in formatted
        assert "2" in formatted


if __name__ == "__main__":
    pytest.main([__file__, "-v"])