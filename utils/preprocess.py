"""
Text Preprocessing Module
Handles all text preprocessing operations including tokenization, lemmatization,
stopword removal, and named entity preservation.
"""

import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import spacy
from typing import List, Tuple, Dict, Set
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('tokenizers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')


class TextPreprocessor:
    """
    Comprehensive text preprocessing class that handles tokenization,
    lemmatization, stopword removal, and NER.
    """

    def __init__(self, language: str = 'english', preserve_entities: bool = True):
        """
        Initialize the preprocessor.

        Args:
            language: Language for stopwords (default: 'english')
            preserve_entities: Whether to preserve named entities (default: True)
        """
        self.language = language
        self.preserve_entities = preserve_entities
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words(language))
        
        # Load spaCy model for NER if preserve_entities is True
        self.nlp = None
        if preserve_entities:
            try:
                self.nlp = spacy.load('en_core_web_sm')
            except OSError:
                logger.warning("spaCy model not found. Download with: python -m spacy download en_core_web_sm")
                self.preserve_entities = False

    def clean_text(self, text: str) -> str:
        """
        Basic text cleaning: remove extra whitespace, special characters.

        Args:
            text: Raw text to clean

        Returns:
            Cleaned text
        """
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.!?\'-]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text

    def sentence_tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into sentences using NLTK.

        Args:
            text: Text to tokenize

        Returns:
            List of sentences
        """
        sentences = sent_tokenize(text)
        return sentences

    def word_tokenize(self, text: str, lowercase: bool = True) -> List[str]:
        """
        Tokenize text into words.

        Args:
            text: Text to tokenize
            lowercase: Whether to convert to lowercase

        Returns:
            List of tokens
        """
        tokens = word_tokenize(text)
        if lowercase:
            tokens = [token.lower() for token in tokens]
        return tokens

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.

        Args:
            tokens: List of tokens

        Returns:
            Filtered tokens
        """
        return [token for token in tokens if token.lower() not in self.stop_words 
                and token.isalnum()]

    def lemmatize(self, tokens: List[str]) -> List[str]:
        """
        Lemmatize tokens.

        Args:
            tokens: List of tokens

        Returns:
            Lemmatized tokens
        """
        return [self.lemmatizer.lemmatize(token) for token in tokens]

    def get_named_entities(self, text: str) -> Set[str]:
        """
        Extract named entities from text using spaCy.

        Args:
            text: Text to analyze

        Returns:
            Set of named entities
        """
        if not self.preserve_entities or not self.nlp:
            return set()

        doc = self.nlp(text)
        entities = {ent.text for ent in doc.ents}
        return entities

    def preprocess_sentence(self, sentence: str, remove_sw: bool = True, 
                           lemmatize: bool = True) -> Tuple[List[str], str]:
        """
        Preprocess a single sentence.

        Args:
            sentence: Sentence to preprocess
            remove_sw: Whether to remove stopwords
            lemmatize: Whether to lemmatize

        Returns:
            Tuple of (processed_tokens, original_sentence)
        """
        # Clean text
        cleaned = self.clean_text(sentence)
        
        # Tokenize
        tokens = self.word_tokenize(cleaned)
        
        # Remove stopwords
        if remove_sw:
            tokens = self.remove_stopwords(tokens)
        
        # Lemmatize
        if lemmatize:
            tokens = self.lemmatize(tokens)
        
        return tokens, sentence

    def preprocess_document(self, text: str, remove_sw: bool = True,
                           lemmatize: bool = True) -> Dict:
        """
        Complete preprocessing pipeline for a document.

        Args:
            text: Full document text
            remove_sw: Whether to remove stopwords
            lemmatize: Whether to lemmatize

        Returns:
            Dictionary containing:
            - original_sentences: List of original sentences
            - processed_tokens: List of processed token lists
            - named_entities: Set of identified entities
            - tokens_with_sentences: Combined tokens and sentences
        """
        logger.info("Starting document preprocessing")
        
        # Clean initial text
        cleaned_text = self.clean_text(text)
        
        # Sentence tokenization
        sentences = self.sentence_tokenize(cleaned_text)
        logger.info(f"Extracted {len(sentences)} sentences")
        
        # Extract named entities
        entities = self.get_named_entities(text)
        logger.info(f"Found {len(entities)} named entities")
        
        # Process each sentence
        processed_tokens = []
        tokens_with_sentences = []
        
        for sentence in sentences:
            tokens, orig_sent = self.preprocess_sentence(
                sentence, 
                remove_sw=remove_sw,
                lemmatize=lemmatize
            )
            processed_tokens.append(tokens)
            tokens_with_sentences.append({
                'sentence': orig_sent,
                'tokens': tokens
            })
        
        result = {
            'original_sentences': sentences,
            'processed_tokens': processed_tokens,
            'named_entities': entities,
            'tokens_with_sentences': tokens_with_sentences,
            'num_sentences': len(sentences),
            'num_words': sum(len(tokens) for tokens in processed_tokens)
        }
        
        logger.info(f"Preprocessing complete: {result['num_sentences']} sentences, "
                   f"{result['num_words']} words")
        
        return result


def test_preprocessor():
    """Test the preprocessor with sample text."""
    sample_text = """
    Artificial Intelligence has revolutionized the tech industry. 
    Machine learning algorithms can now process vast amounts of data. 
    Natural Language Processing is a subset of AI that focuses on text understanding.
    """
    
    preprocessor = TextPreprocessor()
    result = preprocessor.preprocess_document(sample_text)
    
    print("Original Sentences:")
    for i, sent in enumerate(result['original_sentences'], 1):
        print(f"{i}. {sent}")
    
    print("\nNamed Entities Found:")
    print(result['named_entities'])
    
    print("\nProcessed Tokens:")
    for i, tokens in enumerate(result['processed_tokens'], 1):
        print(f"{i}. {tokens}")


if __name__ == "__main__":
    test_preprocessor()