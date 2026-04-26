# Context-Aware Chatbot

A Streamlit-based chatbot using the **SNIPS NLU Benchmark** format for intent detection and entity extraction.

## Features

- **Intent Detection**: 8 SNIPS benchmark intents (BookRestaurant, SearchPlace, GetWeather, etc.)
- **Entity Extraction**: 18 SNIPS entity types (party_size, time, cuisine, date, location, etc.)
- **Context Management**: Maintains conversation history and context
- **Response Generation**: Generates contextual responses using templates

## SNIPS NLU Benchmark

This project uses the [sonos/nlu-benchmark](https://github.com/sonos/nlu-benchmark) dataset format:

### Intents (8 categories)

| Intent | Description | Example |
|--------|-------------|---------|
| `BookRestaurant` | Table reservations | "book a table for 2 at 7pm" |
| `SearchPlace` | Find restaurants/places | "find a chinese restaurant" |
| `GetWeather` | Weather queries | "what's the weather today" |
| `PlayMusic` | Music playback | "play some jazz music" |
| `AddToPlaylist` | Playlist management | "add to my workout playlist" |
| `RateBook` | Rating media | "rate this book 5 stars" |
| `SearchCreativeWork` | Find movies/shows/books | "find the I, Robot TV show" |
| `SearchScreeningEvent` | Movie showtimes | "showtimes for wonder woman" |

### Entity Types (18 slots)

`party_size`, `time`, `cuisine`, `date`, `location`, `genre`, `artist`, `music_item`, `playlist_name`, `object_type`, `rating_value`, `rating`, `media_name`, `type`, `source`, `topic`, `modifier`, `movie_name`

## Project Structure

```
context-aware-chatbot/
├── app.py                      # Streamlit UI (entry point)
├── requirements.txt            # Dependencies
├── README.md                   # Project explanation
├── notebooks/                  # Development & experimentation
│   ├── 01_intent_detection.ipynb
│   ├── 02_entity_extraction.ipynb
│   ├── 03_context_testing.ipynb
├── src/                        # Core logic
│   ├── __init__.py
│   ├── config.py               # Model names, constants (SNIPS intents)
│   ├── preprocessing.py        # Text cleaning
│   ├── intent.py               # Intent detection (SNIPS)
│   ├── entity.py               # NER extraction (SNIPS)
│   ├── context_manager.py      # Conversation memory
│   ├── response_generator.py   # Response templates
│   ├── chatbot.py              # Main pipeline
├── data/
│   ├── snips_sample.json       # SNIPS NLU format dataset
├── models/                     # Cached models
├── utils/                      # Helper functions
│   ├── logger.py
│   ├── helpers.py
└── tests/                      # Unit tests
    ├── test_intent.py
    ├── test_entity.py
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

## Dependencies

- streamlit
- openai
- python-dotenv
- pytest

## Citation

If you use this dataset, please cite:

> Coucke A. et al., "Snips Voice Platform: an embedded Spoken Language Understanding system for private-by-design voice interfaces." 2018, accepted for PIML AI workshop at ICML.