"""
ML-based Entity Extractor using SNIPS NLU Benchmark dataset.

Trains on the real SNIPS data to extract entities using sequence labeling approach.
"""

import json
import os
from typing import Dict, List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import pickle
import re


class EntityClassifier:
    """ML-based entity classifier trained on SNIPS dataset."""
    
    def __init__(self, model_path: str = "models/entity_classifier.pkl"):
        self.model_path = model_path
        self.vectorizer = None
        self.classifier = None
        self.entity_types = []
        self.is_trained = False
        
        # Character-level features
        self._char_patterns = {
            'all_caps': re.compile(r'^[A-Z]+$'),
            'title_case': re.compile(r'^[A-Z][a-z]+$'),
            'has_digit': re.compile(r'\d'),
            'all_lower': re.compile(r'^[a-z]+$'),
        }
    
    def _extract_entity_spans(self, text: str, entities: List[Dict]) -> List[Tuple[int, int, str]]:
        """Extract (start, end, label) tuples from entity annotations."""
        spans = []
        for ent in entities:
            spans.append((ent['start'], ent['end'], ent['entity']))
        return spans
    
    def _create_token_features(self, text: str, position: int) -> Dict:
        """Create features for a character position."""
        features = {}
        
        # Basic character features
        features['char'] = text[position] if position < len(text) else ''
        features['is_upper'] = text[position].isupper() if position < len(text) else False
        features['is_lower'] = text[position].islower() if position < len(text) else False
        features['is_digit'] = text[position].isdigit() if position < len(text) else False
        features['is_space'] = text[position].isspace() if position < len(text) else False
        
        # Context features
        window = 3
        prefix = []
        for i in range(max(0, position - window), position):
            prefix.append(text[i])
        features['prefix'] = ''.join(prefix)
        
        suffix = []
        for i in range(position, min(len(text), position + window)):
            suffix.append(text[i])
        features['suffix'] = ''.join(suffix)
        
        # Word boundary features
        features['start_of_word'] = (position == 0 or text[position - 1].isspace())
        features['end_of_word'] = (position >= len(text) - 1 or text[position + 1].isspace())
        
        return features
    
    def load_data(self, data_path: str = "data/snips_sample.json") -> Tuple[List[str], List[str]]:
        """Load SNIPS dataset and extract texts with BIO-like labels."""
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        examples = data['rasa_nlu_data']['common_examples']
        
        # Collect all entity types
        all_entity_types = set()
        for ex in examples:
            for ent in ex.get('entities', []):
                all_entity_types.add(ent['entity'])
        
        self.entity_types = sorted(list(all_entity_types))
        print(f"Found {len(self.entity_types)} entity types: {self.entity_types}")
        
        # Create training data at word level
        X_words = []
        y_labels = []
        
        for ex in examples:
            text = ex['text']
            entities = ex.get('entities', [])
            
            # Create entity map
            entity_map = {}
            for ent in entities:
                for i in range(ent['start'], ent['end']):
                    entity_map[i] = ent['entity']
            
            # Tokenize and label
            words = text.split()
            current_pos = 0
            
            for word in words:
                # Find word position in text
                word_start = text.find(word, current_pos)
                word_end = word_start + len(word)
                
                # Get entity for this word (majority label)
                labels = []
                for i in range(word_start, word_end):
                    if i in entity_map:
                        labels.append(entity_map[i])
                
                # Use word text as feature
                X_words.append(word)
                
                # Label: entity type or 'O' for no entity
                if labels:
                    y_labels.append(labels[0])  # Use first entity
                else:
                    y_labels.append('O')
                
                current_pos = word_end
        
        return X_words, y_labels
    
    def train(self, data_path: str = "data/snips_sample.json", test_size: float = 0.2) -> Dict:
        """
        Train the entity classifier on SNIPS data.
        
        Args:
            data_path: Path to SNIPS dataset
            test_size: Fraction for test split
            
        Returns:
            Dictionary with training metrics
        """
        print("Loading SNIPS dataset for entity extraction...")
        words, labels = self.load_data(data_path)
        
        print(f"\nTotal word tokens: {len(words)}")
        
        # Count entity distribution
        entity_counts = {}
        for label in labels:
            entity_counts[label] = entity_counts.get(label, 0) + 1
        print(f"Entity distribution: {entity_counts}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            words, labels, test_size=test_size, random_state=42, stratify=None
        )
        
        print(f"\nTraining: {len(X_train)} examples")
        print(f"Testing: {len(X_test)} examples")
        
        # Create TF-IDF features
        print("\nBuilding TF-IDF features...")
        self.vectorizer = TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(2, 4),
            max_features=3000,
            min_df=1
        )
        
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        print(f"Feature dimension: {X_train_vec.shape[1]}")
        
        # Train classifier
        print("\nTraining Logistic Regression...")
        self.classifier = LogisticRegression(
            max_iter=1000,
            solver='lbfgs',
            C=1.0,
            random_state=42,
            class_weight='balanced'
        )
        
        self.classifier.fit(X_train_vec, y_train)
        
        # Evaluate
        y_pred = self.classifier.predict(X_test_vec)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n{'='*50}")
        print(f"Entity Training Complete!")
        print(f"{'='*50}")
        print(f"Accuracy: {accuracy:.2%}")
        
        # Filter to show only entity (non-O) results
        entity_labels = [l for l in self.entity_types]
        if entity_labels:
            print(f"\nEntity Types: {entity_labels}")
        
        self.is_trained = True
        
        # Save model
        self.save()
        
        return {
            "accuracy": accuracy,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "num_entity_types": len(self.entity_types)
        }
    
    def extract(self, text: str) -> Dict[str, List[Dict]]:
        """
        Extract entities from input text.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary of extracted entities by type
        """
        if not self.is_trained:
            return {}
        
        # Tokenize text
        words = text.split()
        
        if not words:
            return {}
        
        # Transform and predict
        words_vec = self.vectorizer.transform(words)
        predictions = self.classifier.predict(words_vec)
        probabilities = self.classifier.predict_proba(words_vec)
        
        # Build entity results
        entities = {}
        current_pos = 0
        
        for word, pred, prob in zip(words, predictions, probabilities):
            word_start = text.find(word, current_pos)
            word_end = word_start + len(word)
            
            if pred != 'O':
                if pred not in entities:
                    entities[pred] = []
                
                confidence = max(prob)
                entities[pred].append({
                    "text": word,
                    "start": word_start,
                    "end": word_end,
                    "confidence": confidence
                })
            
            current_pos = word_end
        
        return entities
    
    def save(self):
        """Save trained model to disk."""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        
        model_data = {
            "vectorizer": self.vectorizer,
            "classifier": self.classifier,
            "entity_types": self.entity_types
        }
        
        with open(self.model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\nEntity model saved to: {self.model_path}")
    
    def load(self) -> bool:
        """Load trained model from disk."""
        if not os.path.exists(self.model_path):
            return False
        
        try:
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.vectorizer = model_data["vectorizer"]
            self.classifier = model_data["classifier"]
            self.entity_types = model_data["entity_types"]
            self.is_trained = True
            
            print(f"Entity model loaded from: {self.model_path}")
            return True
        except Exception as e:
            print(f"Error loading entity model: {e}")
            return False


def train_and_save():
    """Train the entity classifier and save model."""
    classifier = EntityClassifier()
    metrics = classifier.train()
    return classifier, metrics


if __name__ == "__main__":
    classifier, metrics = train_and_save()
    print(f"\nFinal metrics: {metrics}")