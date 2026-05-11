"""
Feature Extraction Module
Handles TF-IDF computation, cosine similarity, and other feature extraction
for text summarization.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple
import logging
from collections import Counter
import math

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    Feature extraction class for computing TF-IDF, cosine similarity,
    and other text features for summarization.
    """

    def __init__(self, max_features: int = 5000):
        """
        Initialize the feature extractor.

        Args:
            max_features: Maximum number of features for TF-IDF
        """
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            lowercase=True,
            ngram_range=(1, 2)
        )
        self.tfidf_matrix = None
        self.sentences = []

    def compute_tfidf(self, sentences: List[str]) -> np.ndarray:
        """
        Compute TF-IDF matrix for sentences.

        Args:
            sentences: List of sentences

        Returns:
            TF-IDF matrix (num_sentences x num_features)
        """
        self.sentences = sentences
        self.tfidf_matrix = self.vectorizer.fit_transform(sentences).toarray()
        logger.info(f"Computed TF-IDF matrix: {self.tfidf_matrix.shape}")
        return self.tfidf_matrix

    def cosine_similarity_matrix(self, vectors: np.ndarray = None) -> np.ndarray:
        """
        Compute cosine similarity matrix between sentences.

        Args:
            vectors: Matrix of vectors (default: uses stored TF-IDF matrix)

        Returns:
            Cosine similarity matrix
        """
        if vectors is None:
            if self.tfidf_matrix is None:
                raise ValueError("No TF-IDF matrix computed. Call compute_tfidf first.")
            vectors = self.tfidf_matrix

        similarity_matrix = cosine_similarity(vectors)
        return similarity_matrix

    def get_sentence_scores_tfidf(self, sentences: List[str]) -> Dict[int, float]:
        """
        Score sentences based on TF-IDF values.
        Score = sum of TF-IDF values for all terms in the sentence.

        Args:
            sentences: List of sentences

        Returns:
            Dictionary of sentence_index -> score
        """
        tfidf_matrix = self.compute_tfidf(sentences)
        
        # Sum TF-IDF scores for each sentence
        scores = {}
        for idx in range(len(sentences)):
            # Sum all TF-IDF values in the sentence
            score = np.sum(tfidf_matrix[idx])
            scores[idx] = score

        # Normalize scores
        max_score = max(scores.values()) if scores else 1
        scores = {k: v / max_score for k, v in scores.items()}

        logger.info(f"Computed TF-IDF scores for {len(sentences)} sentences")
        return scores

    def get_word_frequencies(self, tokens: List[List[str]]) -> Dict[str, float]:
        """
        Compute word frequency scores across all sentences.

        Args:
            tokens: List of token lists (one per sentence)

        Returns:
            Dictionary of word -> frequency
        """
        all_tokens = [token for sentence_tokens in tokens for token in sentence_tokens]
        token_counts = Counter(all_tokens)
        
        total = sum(token_counts.values())
        frequencies = {token: count / total for token, count in token_counts.items()}
        
        return frequencies

    def get_position_scores(self, num_sentences: int) -> Dict[int, float]:
        """
        Score sentences based on their position in the document.
        Earlier sentences typically are more important.

        Args:
            num_sentences: Total number of sentences

        Returns:
            Dictionary of sentence_index -> position_score
        """
        scores = {}
        for i in range(num_sentences):
            # Linear decay from 1.0 to 0.5
            score = 1.0 - (i / num_sentences) * 0.5
            scores[i] = score
        
        return scores

    def get_sentence_length_scores(self, sentences: List[str]) -> Dict[int, float]:
        """
        Score sentences based on their length.
        Prefers sentences of medium length (not too short, not too long).

        Args:
            sentences: List of sentences

        Returns:
            Dictionary of sentence_index -> length_score
        """
        scores = {}
        lengths = [len(s.split()) for s in sentences]
        
        avg_length = np.mean(lengths) if lengths else 1
        std_length = np.std(lengths) if lengths else 1
        
        for idx, length in enumerate(lengths):
            # Score based on deviation from average
            if std_length > 0:
                score = 1.0 / (1.0 + abs(length - avg_length) / std_length)
            else:
                score = 1.0
            scores[idx] = score
        
        return scores

    def combine_scores(self, score_dicts: List[Dict[int, float]], 
                      weights: List[float] = None) -> Dict[int, float]:
        """
        Combine multiple scoring methods with weighted average.

        Args:
            score_dicts: List of score dictionaries
            weights: Weights for each scoring method (default: equal)

        Returns:
            Combined scores
        """
        num_methods = len(score_dicts)
        
        if weights is None:
            weights = [1.0 / num_methods] * num_methods
        
        if len(weights) != num_methods:
            raise ValueError("Number of weights must match number of score dictionaries")
        
        # Normalize weights
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]
        
        num_sentences = len(score_dicts[0])
        combined = {i: 0.0 for i in range(num_sentences)}
        
        for score_dict, weight in zip(score_dicts, weights):
            for idx, score in score_dict.items():
                combined[idx] += score * weight
        
        return combined

    def get_similarity_to_centroid(self, sentences: List[str]) -> Dict[int, float]:
        """
        Score sentences based on similarity to the document centroid.
        Centroid is computed as the average of all sentence vectors.

        Args:
            sentences: List of sentences

        Returns:
            Dictionary of sentence_index -> similarity_score
        """
        tfidf_matrix = self.compute_tfidf(sentences)
        
        # Compute centroid
        centroid = np.mean(tfidf_matrix, axis=0)
        
        # Compute similarity of each sentence to centroid
        scores = {}
        for idx in range(len(sentences)):
            # Cosine similarity
            similarity = cosine_similarity([tfidf_matrix[idx]], [centroid])[0][0]
            scores[idx] = similarity
        
        # Normalize
        max_score = max(scores.values()) if scores else 1
        scores = {k: v / max_score for k, v in scores.items()}
        
        return scores

    def extract_keywords(self, sentences: List[str], top_n: int = 10) -> List[str]:
        """
        Extract top keywords from sentences using TF-IDF.

        Args:
            sentences: List of sentences
            top_n: Number of keywords to extract

        Returns:
            List of top keywords
        """
        self.compute_tfidf(sentences)
        
        # Get feature names
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Compute average TF-IDF for each feature
        avg_tfidf = np.mean(self.tfidf_matrix, axis=0).flatten()
        
        # Get top indices
        top_indices = np.argsort(avg_tfidf)[-top_n:][::-1]
        
        keywords = [feature_names[i] for i in top_indices]
        return keywords


class SimilarityMatrix:
    """Helper class for managing sentence similarity matrices."""

    def __init__(self, sentences: List[str]):
        """
        Initialize with sentences.

        Args:
            sentences: List of sentences
        """
        self.sentences = sentences
        self.extractor = FeatureExtractor()
        self.similarity_matrix = None

    def compute(self) -> np.ndarray:
        """
        Compute cosine similarity matrix.

        Returns:
            Similarity matrix
        """
        tfidf_matrix = self.extractor.compute_tfidf(self.sentences)
        self.similarity_matrix = self.extractor.cosine_similarity_matrix(tfidf_matrix)
        return self.similarity_matrix

    def get_most_similar(self, sentence_idx: int, top_n: int = 5) -> List[Tuple[int, float]]:
        """
        Get most similar sentences to a given sentence.

        Args:
            sentence_idx: Index of the query sentence
            top_n: Number of similar sentences to return

        Returns:
            List of (sentence_index, similarity_score) tuples
        """
        if self.similarity_matrix is None:
            self.compute()

        similarities = self.similarity_matrix[sentence_idx]
        
        # Get top indices (excluding the sentence itself)
        top_indices = np.argsort(similarities)[::-1][1:top_n+1]
        
        results = [(idx, similarities[idx]) for idx in top_indices]
        return results


def test_feature_extractor():
    """Test feature extractor with sample sentences."""
    sentences = [
        "Machine learning is a subset of artificial intelligence.",
        "Deep learning uses neural networks to process data.",
        "Natural language processing helps computers understand text.",
        "Computer vision enables machines to interpret images.",
        "Artificial intelligence is transforming technology."
    ]

    extractor = FeatureExtractor()
    
    # Test TF-IDF scoring
    scores = extractor.get_sentence_scores_tfidf(sentences)
    print("TF-IDF Scores:")
    for idx, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        print(f"  {idx}: {score:.4f} - {sentences[idx]}")
    
    # Test similarity matrix
    sim_matrix = SimilarityMatrix(sentences)
    sim_matrix.compute()
    print("\nMost similar to sentence 0:")
    similar = sim_matrix.get_most_similar(0, top_n=3)
    for idx, score in similar:
        print(f"  {idx}: {score:.4f} - {sentences[idx]}")
    
    # Test keyword extraction
    keywords = extractor.extract_keywords(sentences, top_n=10)
    print(f"\nTop Keywords: {keywords}")


if __name__ == "__main__":
    test_feature_extractor()