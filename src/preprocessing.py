"""Text preprocessing utilities."""

import re


def clean_text(text: str) -> str:
    """Clean and normalize input text."""
    if not text:
        return ""
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,!?\'"-]', '', text)
    
    return text


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace in text."""
    return ' '.join(text.split())


def remove_urls(text: str) -> str:
    """Remove URLs from text."""
    return re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)


def remove_emails(text: str) -> str:
    """Remove email addresses from text."""
    return re.sub(r'\S+@\S+', '', text)


def preprocess(text: str) -> str:
    """Full preprocessing pipeline."""
    text = remove_urls(text)
    text = remove_emails(text)
    text = clean_text(text)
    text = normalize_whitespace(text)
    return text