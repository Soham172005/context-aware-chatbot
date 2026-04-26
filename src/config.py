# Configuration constants
MODEL_NAME = "gpt-3.5-turbo"
EMBEDDING_MODEL = "text-embedding-ada-002"

# SNIPS NLU Benchmark intents (7 core intents)
INTENTS = [
    "BookRestaurant",
    "SearchPlace",
    "GetWeather",
    "PlayMusic",
    "AddToPlaylist",
    "RateBook",
    "SearchCreativeWork",
    "SearchScreeningEvent"
]

# SNIPS entity types
ENTITY_TYPES = [
    "party_size",
    "time",
    "cuisine",
    "date",
    "location",
    "genre",
    "artist",
    "music_item",
    "playlist_name",
    "object_type",
    "rating_value",
    "rating",
    "media_name",
    "type",
    "source",
    "topic",
    "modifier",
    "movie_name"
]

# Context settings
MAX_CONTEXT_MESSAGES = 10
CONTEXT_WINDOW_SIZE = 5

# Response templates
DEFAULT_RESPONSE = "I'm here to help! Can you provide more details?"
FALLBACK_RESPONSE = "I didn't understand that. Could you rephrase?"