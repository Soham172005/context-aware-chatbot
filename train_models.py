"""Train ML models on SNIPS dataset."""

from src.chatbot import Chatbot

# Create chatbot with ML enabled
chatbot = Chatbot(use_ml=True)

# Train on SNIPS data
print("Training ML models on SNIPS data...")
metrics = chatbot.train_ml_models()

print("\n" + "="*50)
print("TRAINING COMPLETE")
print("="*50)
print(f"Intent Accuracy: {metrics['intent']['accuracy']:.2%}")
print(f"Entity Accuracy: {metrics['entity']['accuracy']:.2%}")
print(f"Training samples: {metrics['intent']['train_size']}")
print(f"Entity types: {metrics['entity']['num_entity_types']}")