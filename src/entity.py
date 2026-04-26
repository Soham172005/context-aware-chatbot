"""Entity extraction module (NER) - SNIPS NLU Benchmark format."""

import re
from typing import Dict, List, Optional
from .config import ENTITY_TYPES


class EntityExtractor:
    """Extracts named entities from text using SNIPS entity types."""
    
    def __init__(self):
        self.entity_types = ENTITY_TYPES
        # SNIPS entity patterns
        self._patterns = {
            "party_size": [
                r'\b(one|two|three|four|five|six|seven|eight|nine|ten)\b',
                r'\b\d+\s*(people|persons|guests)?\b'
            ],
            "time": [
                r'\b\d{1,2}:\d{2}\s*(am|pm)?\b',
                r'\b\d{1,2}\s*(am|pm)\b',
                r'\b\d{1,2}\s*o\'?clock\b',
                r'\b(breakfast|lunch|dinner)\s*time\b'
            ],
            "cuisine": [
                r'\b(italian|mexican|chinese|japanese|indian|french|thai|vietnamese|korean|american|mediterranean|chinese|spanish)\b'
            ],
            "date": [
                r'\b(today|tomorrow|yesterday|monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekend|this\s+week|next\s+week)\b',
                r'\b\d{1,2}/\d{1,2}/\d{2,4}\b',
                r'\b\d{4}-\d{2}-\d{2}\b'
            ],
            "location": [
                r'\b(near me|downtown|city center|city|paris|london|new york|boston|chicago|los angeles|seattle|miami)\b',
                r'\b(in|at|near)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
            ],
            "genre": [
                r'\b(jazz|rock|pop|classical|hip-hop|rap|electronic|country|r&b|indie|metal|blues|folk)\b'
            ],
            "artist": [
                r'\b(by|from)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
            ],
            "music_item": [
                r'\b(song|album|track|playlist|latest|new)\b'
            ],
            "playlist_name": [
                r'\b(my\s+\w+\s+playlist|workout|favorites|party|chill|driving|roadtrip)\b'
            ],
            "rating_value": [
                r'\b\d+(\.\d+)?\b'
            ],
            "rating": [
                r'\b(stars?|out of \d+)\b'
            ],
            "media_name": [
                r'\b(I, Robot|Star Wars|House of Cards|Wonder Woman|Batman|Avatar|Top Gun)\b'
            ],
            "type": [
                r'\b(movie|film|series|show|tv show|television|book|novel)\b'
            ],
            "source": [
                r'\b(netflix|spotify|apple music|amazon|hulu|disney\+)\b'
            ],
            "movie_name": [
                r'\b(Wonder Woman|Batman|Avatar|Top Gun|Spider-Man|Iron Man|Thor)\b'
            ]
        }
    
    def extract(self, text: str) -> Dict[str, List[Dict]]:
        """
        Extract entities from text.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary of extracted entities by type
        """
        entities = {}
        
        for entity_type, patterns in self._patterns.items():
            entities[entity_type] = []
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    entities[entity_type].append({
                        "text": match.group(),
                        "start": match.start(),
                        "end": match.end()
                    })
        
        return entities
    
    def get_unique_entities(self, text: str) -> List[Dict]:
        """Get unique entities without duplicates."""
        extracted = self.extract(text)
        unique_entities = []
        
        for entity_type, matches in extracted.items():
            seen = set()
            for match in matches:
                if match["text"] not in seen:
                    seen.add(match["text"])
                    unique_entities.append({
                        "type": entity_type,
                        "text": match["text"]
                    })
        
        return unique_entities
    
    def format_entities(self, entities: Dict[str, List[Dict]]) -> str:
        """Format extracted entities for display."""
        if not entities or all(not v for v in entities.values()):
            return "No entities found."
        
        output = []
        for entity_type, matches in entities.items():
            if matches:
                values = [m["text"] for m in matches]
                output.append(f"{entity_type}: {', '.join(values)}")
        
        return " | ".join(output) if output else "No entities found."