"""
Text Summarization Module
Implements two extractive summarization algorithms:
1. TF-IDF based sentence scoring
2. TextRank graph-based summarization
"""

import numpy as np
import networkx as nx
from typing import List, Dict, Tuple
import logging
from dataclasses import dataclass

from .preprocess import TextPreprocessor
from .feature_extraction import FeatureExtractor

logger = logging.getLogger(__name__)


@dataclass
class SummaryResult:
    """Data class for summary results."""
    summary: str
    selected_indices: List[int]
    scores: Dict[int, float]
    algorithm: str
    compression_ratio: float
    num_sentences_original: int
    num_sentences_summary: int


class TFIDFSummarizer:
    """
    TF-IDF based extractive summarizer.
    Uses word frequency and position to select important sentences.
    """

    def __init__(self, language: str = 'english'):
        """
        Initialize the TF-IDF summarizer.

        Args:
            language: Language for preprocessing
        """
        self.preprocessor = TextPreprocessor(language=language)
        self.extractor = FeatureExtractor()

    def summarize(self, text: str, num_sentences: int = None, 
                  ratio: float = 0.3) -> SummaryResult:
        """
        Generate summary using TF-IDF based sentence scoring.

        Args:
            text: Input text to summarize
            num_sentences: Number of sentences to include in summary
            ratio: If num_sentences not provided, use this ratio (0-1)

        Returns:
            SummaryResult object
        """
        logger.info("Starting TF-IDF summarization")
        
        # Preprocess text
        processed = self.preprocessor.preprocess_document(text)
        sentences = processed['original_sentences']
        
        if not sentences:
            return SummaryResult(
                summary="",
                selected_indices=[],
                scores={},
                algorithm="TF-IDF",
                compression_ratio=1.0,
                num_sentences_original=0,
                num_sentences_summary=0
            )
        
        # Determine number of sentences to select
        if num_sentences is None:
            num_sentences = max(1, int(len(sentences) * ratio))
        num_sentences = min(num_sentences, len(sentences))
        
        # Compute TF-IDF scores
        tfidf_scores = self.extractor.get_sentence_scores_tfidf(sentences)
        
        # Combine with position scores
        position_scores = self.preprocessor.lemmatizer.__class__.__bases__[0]  # Dummy - will fix
        # Use only TF-IDF for now, can add position weighting
        
        # Select top sentences by score while maintaining order
        sorted_indices = sorted(
            tfidf_scores.keys(),
            key=lambda x: tfidf_scores[x],
            reverse=True
        )[:num_sentences]
        
        # Maintain original order
        selected_indices = sorted(sorted_indices)
        
        # Build summary
        summary_sentences = [sentences[i] for i in selected_indices]
        summary = " ".join(summary_sentences)
        
        # Calculate compression ratio
        compression_ratio = len(summary) / len(text)
        
        logger.info(f"TF-IDF Summary: {num_sentences}/{len(sentences)} sentences, "
                   f"compression ratio: {compression_ratio:.2%}")
        
        return SummaryResult(
            summary=summary,
            selected_indices=selected_indices,
            scores=tfidf_scores,
            algorithm="TF-IDF",
            compression_ratio=compression_ratio,
            num_sentences_original=len(sentences),
            num_sentences_summary=num_sentences
        )


class TextRankSummarizer:
    """
    TextRank graph-based extractive summarizer.
    Uses PageRank algorithm on sentence similarity graph.
    """

    def __init__(self, language: str = 'english', damping_factor: float = 0.85):
        """
        Initialize the TextRank summarizer.

        Args:
            language: Language for preprocessing
            damping_factor: Damping factor for PageRank (default: 0.85)
        """
        self.preprocessor = TextPreprocessor(language=language)
        self.extractor = FeatureExtractor()
        self.damping_factor = damping_factor

    def build_similarity_graph(self, sentences: List[str], 
                              threshold: float = 0.1) -> nx.Graph:
        """
        Build a graph where nodes are sentences and edges are similarity.

        Args:
            sentences: List of sentences
            threshold: Minimum similarity threshold for edges

        Returns:
            NetworkX graph
        """
        graph = nx.Graph()
        
        # Add nodes
        for i in range(len(sentences)):
            graph.add_node(i)
        
        # Compute similarity matrix
        tfidf_matrix = self.extractor.compute_tfidf(sentences)
        similarity_matrix = self.extractor.cosine_similarity_matrix(tfidf_matrix)
        
        # Add edges based on similarity
        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                similarity = similarity_matrix[i][j]
                
                if similarity > threshold:
                    graph.add_edge(i, j, weight=similarity)
        
        logger.info(f"Built graph with {len(sentences)} nodes and {graph.number_of_edges()} edges")
        return graph

    def rank_sentences(self, graph: nx.Graph, iterations: int = 100) -> Dict[int, float]:
        """
        Rank sentences using PageRank on the similarity graph.

        Args:
            graph: Similarity graph
            iterations: Number of PageRank iterations

        Returns:
            Dictionary of sentence_index -> PageRank score
        """
        scores = nx.pagerank(
            graph,
            alpha=self.damping_factor,
            max_iter=iterations,
            weight='weight'
        )
        return scores

    def summarize(self, text: str, num_sentences: int = None,
                  ratio: float = 0.3, similarity_threshold: float = 0.1) -> SummaryResult:
        """
        Generate summary using TextRank algorithm.

        Args:
            text: Input text to summarize
            num_sentences: Number of sentences to include in summary
            ratio: If num_sentences not provided, use this ratio (0-1)
            similarity_threshold: Minimum similarity for graph edges

        Returns:
            SummaryResult object
        """
        logger.info("Starting TextRank summarization")
        
        # Preprocess text
        processed = self.preprocessor.preprocess_document(text)
        sentences = processed['original_sentences']
        
        if not sentences:
            return SummaryResult(
                summary="",
                selected_indices=[],
                scores={},
                algorithm="TextRank",
                compression_ratio=1.0,
                num_sentences_original=0,
                num_sentences_summary=0
            )
        
        # Determine number of sentences
        if num_sentences is None:
            num_sentences = max(1, int(len(sentences) * ratio))
        num_sentences = min(num_sentences, len(sentences))
        
        # Build similarity graph
        graph = self.build_similarity_graph(sentences, threshold=similarity_threshold)
        
        # Rank sentences
        scores = self.rank_sentences(graph)
        
        # Select top sentences by rank while maintaining order
        sorted_indices = sorted(
            scores.keys(),
            key=lambda x: scores.get(x, 0),
            reverse=True
        )[:num_sentences]
        
        # Maintain original order
        selected_indices = sorted(sorted_indices)
        
        # Build summary
        summary_sentences = [sentences[i] for i in selected_indices]
        summary = " ".join(summary_sentences)
        
        # Calculate compression ratio
        compression_ratio = len(summary) / len(text) if len(text) > 0 else 1.0
        
        logger.info(f"TextRank Summary: {num_sentences}/{len(sentences)} sentences, "
                   f"compression ratio: {compression_ratio:.2%}")
        
        return SummaryResult(
            summary=summary,
            selected_indices=selected_indices,
            scores=scores,
            algorithm="TextRank",
            compression_ratio=compression_ratio,
            num_sentences_original=len(sentences),
            num_sentences_summary=num_sentences
        )


class HybridSummarizer:
    """
    Hybrid summarizer combining TF-IDF and TextRank approaches.
    """

    def __init__(self, language: str = 'english', tfidf_weight: float = 0.5,
                 textrank_weight: float = 0.5):
        """
        Initialize hybrid summarizer.

        Args:
            language: Language for preprocessing
            tfidf_weight: Weight for TF-IDF scores
            textrank_weight: Weight for TextRank scores
        """
        self.tfidf_summarizer = TFIDFSummarizer(language=language)
        self.textrank_summarizer = TextRankSummarizer(language=language)
        self.tfidf_weight = tfidf_weight
        self.textrank_weight = textrank_weight

    def summarize(self, text: str, num_sentences: int = None,
                  ratio: float = 0.3) -> SummaryResult:
        """
        Generate summary using hybrid approach.

        Args:
            text: Input text to summarize
            num_sentences: Number of sentences to include
            ratio: Ratio of sentences to include if num_sentences not provided

        Returns:
            SummaryResult object
        """
        logger.info("Starting Hybrid summarization")
        
        # Get summaries from both algorithms
        tfidf_result = self.tfidf_summarizer.summarize(text, num_sentences, ratio)
        textrank_result = self.textrank_summarizer.summarize(text, num_sentences, ratio)
        
        # Normalize scores
        tfidf_scores = tfidf_result.scores
        textrank_scores = textrank_result.scores
        
        # Combine scores
        combined_scores = {}
        for idx in tfidf_scores:
            tfidf_norm = tfidf_scores.get(idx, 0) / max(tfidf_scores.values()) if tfidf_scores else 0
            textrank_norm = textrank_scores.get(idx, 0) / max(textrank_scores.values()) if textrank_scores else 0
            
            combined_scores[idx] = (
                tfidf_norm * self.tfidf_weight +
                textrank_norm * self.textrank_weight
            )
        
        # Preprocess to get sentences
        preprocessor = TextPreprocessor()
        processed = preprocessor.preprocess_document(text)
        sentences = processed['original_sentences']
        
        if not sentences:
            return tfidf_result
        
        # Determine number of sentences
        if num_sentences is None:
            num_sentences = max(1, int(len(sentences) * ratio))
        num_sentences = min(num_sentences, len(sentences))
        
        # Select top sentences
        sorted_indices = sorted(
            combined_scores.keys(),
            key=lambda x: combined_scores[x],
            reverse=True
        )[:num_sentences]
        
        selected_indices = sorted(sorted_indices)
        summary_sentences = [sentences[i] for i in selected_indices]
        summary = " ".join(summary_sentences)
        
        compression_ratio = len(summary) / len(text) if len(text) > 0 else 1.0
        
        logger.info(f"Hybrid Summary: {num_sentences}/{len(sentences)} sentences")
        
        return SummaryResult(
            summary=summary,
            selected_indices=selected_indices,
            scores=combined_scores,
            algorithm="Hybrid",
            compression_ratio=compression_ratio,
            num_sentences_original=len(sentences),
            num_sentences_summary=num_sentences
        )


def test_summarizers():
    """Test all summarizers with sample text."""
    sample_text = """
    Artificial Intelligence (AI) is revolutionizing industries worldwide. 
    Machine learning, a subset of AI, enables computers to learn from data without explicit programming. 
    Deep learning uses neural networks to process unstructured data like images and text. 
    Natural language processing helps machines understand and generate human language. 
    Computer vision allows systems to interpret visual information from the world. 
    These technologies are transforming healthcare, finance, transportation, and education. 
    However, they also raise important ethical and privacy concerns. 
    Researchers are working on making AI more transparent and accountable. 
    The future of AI depends on responsible development and deployment.
    """
    
    print("=" * 80)
    print("SUMMARIZATION TESTS")
    print("=" * 80)
    
    # Test TF-IDF
    print("\n--- TF-IDF Summarization ---")
    tfidf = TFIDFSummarizer()
    result = tfidf.summarize(sample_text, ratio=0.4)
    print(f"Summary:\n{result.summary}")
    print(f"\nCompression Ratio: {result.compression_ratio:.2%}")
    
    # Test TextRank
    print("\n\n--- TextRank Summarization ---")
    textrank = TextRankSummarizer()
    result = textrank.summarize(sample_text, ratio=0.4)
    print(f"Summary:\n{result.summary}")
    print(f"Compression Ratio: {result.compression_ratio:.2%}")
    
    # Test Hybrid
    print("\n\n--- Hybrid Summarization ---")
    hybrid = HybridSummarizer()
    result = hybrid.summarize(sample_text, ratio=0.4)
    print(f"Summary:\n{result.summary}")
    print(f"Compression Ratio: {result.compression_ratio:.2%}")


if __name__ == "__main__":
    test_summarizers()