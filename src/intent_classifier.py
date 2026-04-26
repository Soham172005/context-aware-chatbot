"""
ML-based Intent Classifier using SNIPS NLU Benchmark dataset.

Trains on the real SNIPS data to classify user intents.
"""

import json
import os
from typing import Dict, List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import pickle


class IntentClassifier:
    """ML-based intent classifier trained on SNIPS dataset."""
    
    def __init__(self, model_path: str = "models/intent_classifier.pkl"):
        self.model_path = model_path
        self.vectorizer = None
        self.classifier = None
        self.intents = []
        self.is_trained = False
    
    def load_data(self, data_path: str = "data/snips_sample.json") -> Tuple[List[str], List[str]]:
        """Load SNIPS dataset and extract texts/labels."""
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        examples = data['rasa_nlu_data']['common_examples']
        
        texts = [ex['text'] for ex in examples]
        labels = [ex['intent'] for ex in examples]
        
        return texts, labels
    
    def train(self, data_path: str = "data/snips_sample.json", test_size: float = 0.2) -> Dict:
        """
        Train the intent classifier on SNIPS data.
        
        Args:
            data_path: Path to SNIPS dataset
            test_size: Fraction for test split
            
        Returns:
            Dictionary with training metrics
        """
        print("Loading SNIPS dataset...")
        texts, labels = self.load_data(data_path)
        
        # Get unique intents
        self.intents = sorted(list(set(labels)))
        print(f"Found {len(self.intents)} intents: {self.intents}")
        print(f"Total examples: {len(texts)}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=test_size, random_state=42, stratify=labels
        )
        
        print(f"\nTraining: {len(X_train)} examples")
        print(f"Testing: {len(X_test)} examples")
        
        # Create TF-IDF features
        print("\nBuilding TF-IDF features...")
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            min_df=1,
            max_df=0.95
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
        print(f"Training Complete!")
        print(f"{'='*50}")
        print(f"Accuracy: {accuracy:.2%}")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        self.is_trained = True
        
        # Save model
        self.save()
        
        return {
            "accuracy": accuracy,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "num_intents": len(self.intents),
            "num_features": X_train_vec.shape[1]
        }
    
    def predict(self, text: str) -> Dict[str, any]:
        """
        Predict intent for input text.
        
        Args:
            text: User input text
            
        Returns:
            Dictionary with intent, confidence, and all probabilities
        """
        if not self.is_trained:
            return {
                "intent": "Unknown",
                "confidence": 0.0,
                "all_probs": {}
            }
        
        # Transform input
        text_vec = self.vectorizer.transform([text])
        
        # Get prediction and probabilities
        intent = self.classifier.predict(text_vec)[0]
        probs = self.classifier.predict_proba(text_vec)[0]
        
        # Build probability dictionary
        all_probs = {
            intent: prob 
            for intent, prob in zip(self.classifier.classes_, probs)
        }
        
        confidence = max(probs)
        
        return {
            "intent": intent,
            "confidence": confidence,
            "all_probs": all_probs
        }
    
    def save(self):
        """Save trained model to disk."""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        
        model_data = {
            "vectorizer": self.vectorizer,
            "classifier": self.classifier,
            "intents": self.intents
        }
        
        with open(self.model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\nModel saved to: {self.model_path}")
    
    def load(self) -> bool:
        """Load trained model from disk."""
        if not os.path.exists(self.model_path):
            return False
        
        try:
            with open(self.model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.vectorizer = model_data["vectorizer"]
            self.classifier = model_data["classifier"]
            self.intents = model_data["intents"]
            self.is_trained = True
            
            print(f"Model loaded from: {self.model_path}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False


def train_and_save():
    """Train the classifier and save model."""
    classifier = IntentClassifier()
    metrics = classifier.train()
    return classifier, metrics


if __name__ == "__main__":
    classifier, metrics = train_and_save()
    print(f"\nFinal metrics: {metrics}")