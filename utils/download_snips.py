"""
Download utility for SNIPS NLU Benchmark dataset.

Downloads the actual dataset from: https://github.com/sonos/nlu-benchmark

The benchmark has 3 parts:
1. 2016-12-built-in-intents: 328 queries, 10 intents (benchmark results)
2. 2017-06-custom-intent-engines: 7 intents with training data
3. 2018-01-Braun-et-al-extension: Ubuntu, Chatbots, Web Applications
"""

import json
import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

# Base URLs for the datasets - correct paths based on folder structure
BASE_URL = "https://raw.githubusercontent.com/sonos/nlu-benchmark/master"

# 2017-06-custom-intent-engines - each intent is in its own folder
# Files: train_<intent>.json, train_<intent>_full.json, validate_<intent>.json
DATASETS = {
    "BookRestaurant": [
        f"{BASE_URL}/2017-06-custom-intent-engines/BookRestaurant/train_BookRestaurant.json",
        f"{BASE_URL}/2017-06-custom-intent-engines/BookRestaurant/train_BookRestaurant_full.json",
    ],
    "GetWeather": [
        f"{BASE_URL}/2017-06-custom-intent-engines/GetWeather/train_GetWeather.json",
        f"{BASE_URL}/2017-06-custom-intent-engines/GetWeather/train_GetWeather_full.json",
    ],
    "PlayMusic": [
        f"{BASE_URL}/2017-06-custom-intent-engines/PlayMusic/train_PlayMusic.json",
        f"{BASE_URL}/2017-06-custom-intent-engines/PlayMusic/train_PlayMusic_full.json",
    ],
    "AddToPlaylist": [
        f"{BASE_URL}/2017-06-custom-intent-engines/AddToPlaylist/train_AddToPlaylist.json",
        f"{BASE_URL}/2017-06-custom-intent-engines/AddToPlaylist/train_AddToPlaylist_full.json",
    ],
    "RateBook": [
        f"{BASE_URL}/2017-06-custom-intent-engines/RateBook/train_RateBook.json",
        f"{BASE_URL}/2017-06-custom-intent-engines/RateBook/train_RateBook_full.json",
    ],
    "SearchCreativeWork": [
        f"{BASE_URL}/2017-06-custom-intent-engines/SearchCreativeWork/train_SearchCreativeWork.json",
        f"{BASE_URL}/2017-06-custom-intent-engines/SearchCreativeWork/train_SearchCreativeWork_full.json",
    ],
    "SearchScreeningEvent": [
        f"{BASE_URL}/2017-06-custom-intent-engines/SearchScreeningEvent/train_SearchScreeningEvent.json",
        f"{BASE_URL}/2017-06-custom-intent-engines/SearchScreeningEvent/train_SearchScreeningEvent_full.json",
    ],
}


def download_json(url: str) -> Optional[Dict]:
    """Download JSON from URL."""
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return json.loads(response.read().decode('utf-8'))
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return None


def load_snips_dataset(output_dir: str = "data/snips") -> Dict[str, List[Dict]]:
    """
    Load the SNIPS NLU Benchmark dataset.
    
    Args:
        output_dir: Directory to save the dataset
        
    Returns:
        Dictionary with intent -> list of examples
    """
    os.makedirs(output_dir, exist_ok=True)
    all_data = {}
    
    print("Downloading SNIPS NLU Benchmark dataset...")
    print("Source: https://github.com/sonos/nlu-benchmark")
    print()
    
    for intent_name, urls in DATASETS.items():
        print(f"Downloading {intent_name}...")
        
        # Try full dataset first, then fall back to small
        data = None
        for url in urls:
            data = download_json(url)
            if data:
                # Save to file
                filename = f"{intent_name}.json"
                output_path = os.path.join(output_dir, filename)
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                print(f"  Saved to {output_path}")
                
                # Count examples - SNIPS format has intent as top key
                if isinstance(data, dict):
                    for key, value in data.items():
                        if isinstance(value, list):
                            print(f"  Examples: {len(value)}")
                            break
                break
        
        if data:
            all_data[intent_name] = data
        else:
            print(f"  Failed to download")
    
    return all_data


def convert_to_rasa_format(snips_data: Dict, intent_name: str) -> List[Dict]:
    """
    Convert SNIPS format to RASA NLU format for the chatbot.
    
    SNIPS format:
        {"BookRestaurant": [{"data": [{"text": "...", "entity": "slot"}, ...]}]}
    
    RASA format:
        {"text": "...", "intent": "BookRestaurant", "entities": [...]}
    """
    examples = []
    
    # Get the sentences list
    sentences = snips_data.get(intent_name, [])
    
    for sentence in sentences:
        data = sentence.get('data', [])
        
        # Combine all text parts
        full_text = ""
        entities = []
        
        for item in data:
            text = item.get('text', '')
            entity = item.get('entity')
            
            if entity:
                # Calculate character positions
                start = len(full_text)
                end = start + len(text)
                entities.append({
                    "start": start,
                    "end": end,
                    "value": text,
                    "entity": entity
                })
            
            full_text += text
        
        # Create RASA-style example
        examples.append({
            "text": full_text,
            "intent": intent_name,
            "entities": entities
        })
    
    return examples


def load_all_as_rasa(output_dir: str = "data/snips") -> List[Dict]:
    """Load all SNIPS data and convert to RASA format."""
    all_examples = []
    
    for intent_name in DATASETS.keys():
        filepath = os.path.join(output_dir, f"{intent_name}.json")
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            examples = convert_to_rasa_format(data, intent_name)
            all_examples.extend(examples)
            print(f"  {intent_name}: {len(examples)} examples")
    
    return all_examples


def save_combined_rasa(output_path: str = "data/snips_all.json"):
    """Save all SNIPS data in combined RASA format."""
    examples = load_all_as_rasa()
    
    combined = {
        "rasa_nlu_data": {
            "common_examples": examples
        }
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)
    
    print(f"\nTotal: {len(examples)} examples saved to {output_path}")
    return combined


def get_dataset_info() -> Dict:
    """Get information about the SNIPS NLU Benchmark dataset."""
    return {
        "name": "SNIPS NLU Benchmark",
        "source": "https://github.com/sonos/nlu-benchmark",
        "citation": "Coucke A. et al., 'Snips Voice Platform: an embedded Spoken Language Understanding system for private-by-design voice interfaces.' 2018",
        "intents": [
            "BookRestaurant",
            "GetWeather", 
            "PlayMusic",
            "AddToPlaylist",
            "RateBook",
            "SearchCreativeWork",
            "SearchScreeningEvent"
        ],
        "description": "The benchmark contains 7 intents with slot filling annotations. "
                       "Training data has 2000+ examples per intent generated via crowdsourcing."
    }


if __name__ == "__main__":
    print("=" * 60)
    print("SNIPS NLU Benchmark Dataset Loader")
    print("=" * 60)
    print()
    
    info = get_dataset_info()
    print(f"Dataset: {info['name']}")
    print(f"Source: {info['source']}")
    print(f"Intents: {len(info['intents'])}")
    print()
    
    # Try to download
    data = load_snips_dataset()
    
    if data:
        print()
        print("Download complete!")
        print(f"Total intents: {len(data)}")
    else:
        print()
        print("Could not download automatically.")
        print("Please download manually from:")
        print("https://github.com/sonos/nlu-benchmark/tree/master/2017-06-custom-intent-engines")