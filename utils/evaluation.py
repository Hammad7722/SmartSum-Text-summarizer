"""
Evaluation Module
Implements ROUGE metrics (ROUGE-1, ROUGE-2, ROUGE-L) and other evaluation metrics
for assessing summary quality.
"""

from typing import List, Dict, Tuple
from collections import Counter
import logging
import time

logger = logging.getLogger(__name__)


class RougeMetrics:
    """
    ROUGE (Recall-Oriented Understudy for Gisting Evaluation) metrics.
    
    - ROUGE-1: Unigram overlap
    - ROUGE-2: Bigram overlap
    - ROUGE-L: Longest common subsequence
    """

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Tokenize text into words."""
        return text.lower().split()

    @staticmethod
    def _get_ngrams(tokens: List[str], n: int) -> Counter:
        """Extract n-grams from tokens."""
        ngrams = Counter()
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i + n])
            ngrams[ngram] += 1
        return ngrams

    @classmethod
    def compute_rouge1(cls, reference: str, candidate: str) -> Dict[str, float]:
        """
        Compute ROUGE-1 score (unigram overlap).

        Args:
            reference: Reference summary text
            candidate: Candidate summary text

        Returns:
            Dictionary with precision, recall, f1 scores
        """
        ref_tokens = cls._tokenize(reference)
        cand_tokens = cls._tokenize(candidate)

        ref_ngrams = cls._get_ngrams(ref_tokens, 1)
        cand_ngrams = cls._get_ngrams(cand_tokens, 1)

        # Count overlaps
        overlap = sum((cand_ngrams & ref_ngrams).values())

        # Compute metrics
        precision = overlap / sum(cand_ngrams.values()) if sum(cand_ngrams.values()) > 0 else 0
        recall = overlap / sum(ref_ngrams.values()) if sum(ref_ngrams.values()) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    @classmethod
    def compute_rouge2(cls, reference: str, candidate: str) -> Dict[str, float]:
        """
        Compute ROUGE-2 score (bigram overlap).

        Args:
            reference: Reference summary text
            candidate: Candidate summary text

        Returns:
            Dictionary with precision, recall, f1 scores
        """
        ref_tokens = cls._tokenize(reference)
        cand_tokens = cls._tokenize(candidate)

        ref_ngrams = cls._get_ngrams(ref_tokens, 2)
        cand_ngrams = cls._get_ngrams(cand_tokens, 2)

        # Count overlaps
        overlap = sum((cand_ngrams & ref_ngrams).values())

        # Compute metrics
        precision = overlap / sum(cand_ngrams.values()) if sum(cand_ngrams.values()) > 0 else 0
        recall = overlap / sum(ref_ngrams.values()) if sum(ref_ngrams.values()) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    @staticmethod
    def _lcs(ref_tokens: List[str], cand_tokens: List[str]) -> int:
        """Compute length of longest common subsequence."""
        m, n = len(ref_tokens), len(cand_tokens)
        lcs_matrix = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if ref_tokens[i - 1] == cand_tokens[j - 1]:
                    lcs_matrix[i][j] = lcs_matrix[i - 1][j - 1] + 1
                else:
                    lcs_matrix[i][j] = max(lcs_matrix[i - 1][j], lcs_matrix[i][j - 1])

        return lcs_matrix[m][n]

    @classmethod
    def compute_rouge_l(cls, reference: str, candidate: str) -> Dict[str, float]:
        """
        Compute ROUGE-L score (longest common subsequence).

        Args:
            reference: Reference summary text
            candidate: Candidate summary text

        Returns:
            Dictionary with precision, recall, f1 scores
        """
        ref_tokens = cls._tokenize(reference)
        cand_tokens = cls._tokenize(candidate)

        lcs_length = cls._lcs(ref_tokens, cand_tokens)

        precision = lcs_length / len(cand_tokens) if len(cand_tokens) > 0 else 0
        recall = lcs_length / len(ref_tokens) if len(ref_tokens) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    @classmethod
    def compute_all(cls, reference: str, candidate: str) -> Dict[str, Dict[str, float]]:
        """
        Compute all ROUGE metrics.

        Args:
            reference: Reference summary
            candidate: Candidate summary

        Returns:
            Dictionary containing ROUGE-1, ROUGE-2, ROUGE-L scores
        """
        return {
            'ROUGE-1': cls.compute_rouge1(reference, candidate),
            'ROUGE-2': cls.compute_rouge2(reference, candidate),
            'ROUGE-L': cls.compute_rouge_l(reference, candidate)
        }


class SummaryEvaluator:
    """
    Comprehensive summary evaluator with various metrics.
    """

    def __init__(self):
        """Initialize evaluator."""
        pass

    def compute_compression_ratio(self, original: str, summary: str) -> float:
        """
        Compute compression ratio (summary_length / original_length).

        Args:
            original: Original text
            summary: Summary text

        Returns:
            Compression ratio (0-1)
        """
        if len(original) == 0:
            return 0
        return len(summary) / len(original)

    def compute_sentence_compression_ratio(self, num_original_sentences: int,
                                          num_summary_sentences: int) -> float:
        """
        Compute sentence-level compression ratio.

        Args:
            num_original_sentences: Number of sentences in original
            num_summary_sentences: Number of sentences in summary

        Returns:
            Sentence compression ratio
        """
        if num_original_sentences == 0:
            return 0
        return num_summary_sentences / num_original_sentences

    def compute_rouge_scores(self, reference: str, candidate: str) -> Dict:
        """
        Compute all ROUGE scores.

        Args:
            reference: Reference summary
            candidate: Candidate summary

        Returns:
            Dictionary with all ROUGE scores
        """
        return RougeMetrics.compute_all(reference, candidate)

    def compute_lexical_overlap(self, text1: str, text2: str) -> float:
        """
        Compute lexical overlap (Jaccard similarity) between two texts.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Jaccard similarity (0-1)
        """
        tokens1 = set(text1.lower().split())
        tokens2 = set(text2.lower().split())

        if len(tokens1) == 0 and len(tokens2) == 0:
            return 1.0

        intersection = len(tokens1 & tokens2)
        union = len(tokens1 | tokens2)

        if union == 0:
            return 0
        return intersection / union

    def compute_semantic_density(self, text: str) -> float:
        """
        Compute semantic density (ratio of non-stopword tokens).
        Higher values indicate more semantic content.

        Args:
            text: Input text

        Returns:
            Semantic density (0-1)
        """
        from nltk.corpus import stopwords
        
        stop_words = set(stopwords.words('english'))
        tokens = text.lower().split()
        
        if len(tokens) == 0:
            return 0
        
        semantic_tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
        return len(semantic_tokens) / len(tokens)

    def compute_fluency_score(self, text: str) -> float:
        """
        Estimate fluency based on sentence length and punctuation.
        Higher is better (within reasonable bounds).

        Args:
            text: Input text

        Returns:
            Fluency score (0-1)
        """
        sentences = text.split('.')
        if len(sentences) == 0:
            return 0
        
        # Average sentence length
        tokens = text.split()
        if len(sentences) == 0:
            return 0
        
        avg_sentence_length = len(tokens) / len(sentences)
        
        # Ideal sentence length is 15-20 words
        ideal_length = 17.5
        
        # Score decreases as distance from ideal increases
        distance = abs(avg_sentence_length - ideal_length)
        fluency = max(0, 1 - (distance / ideal_length))
        
        return fluency

    def get_full_evaluation(self, original: str, summary: str,
                           reference_summary: str = None,
                           num_original_sentences: int = None,
                           num_summary_sentences: int = None,
                           execution_time: float = None) -> Dict:
        """
        Compute comprehensive evaluation metrics.

        Args:
            original: Original text
            summary: Generated summary
            reference_summary: Reference summary (optional)
            num_original_sentences: Number of original sentences
            num_summary_sentences: Number of summary sentences
            execution_time: Execution time in seconds

        Returns:
            Dictionary with all evaluation metrics
        """
        metrics = {
            'compression_ratio': self.compute_compression_ratio(original, summary),
            'lexical_overlap': self.compute_lexical_overlap(original, summary),
            'semantic_density_original': self.compute_semantic_density(original),
            'semantic_density_summary': self.compute_semantic_density(summary),
            'fluency_score': self.compute_fluency_score(summary)
        }

        if num_original_sentences and num_summary_sentences:
            metrics['sentence_compression_ratio'] = self.compute_sentence_compression_ratio(
                num_original_sentences, num_summary_sentences
            )

        if reference_summary:
            metrics['rouge_scores'] = self.compute_rouge_scores(reference_summary, summary)

        if execution_time:
            metrics['execution_time_seconds'] = execution_time

        return metrics


class EvaluationReporter:
    """Generate human-readable evaluation reports."""

    @staticmethod
    def format_metrics(metrics: Dict) -> str:
        """
        Format metrics dictionary into readable string.

        Args:
            metrics: Metrics dictionary

        Returns:
            Formatted string report
        """
        report = []
        report.append("=" * 60)
        report.append("EVALUATION METRICS")
        report.append("=" * 60)

        if 'compression_ratio' in metrics:
            ratio = metrics['compression_ratio']
            report.append(f"Compression Ratio: {ratio:.2%}")

        if 'sentence_compression_ratio' in metrics:
            ratio = metrics['sentence_compression_ratio']
            report.append(f"Sentence Compression Ratio: {ratio:.2%}")

        if 'lexical_overlap' in metrics:
            overlap = metrics['lexical_overlap']
            report.append(f"Lexical Overlap: {overlap:.2%}")

        if 'semantic_density_original' in metrics and 'semantic_density_summary' in metrics:
            orig = metrics['semantic_density_original']
            summ = metrics['semantic_density_summary']
            report.append(f"Semantic Density (Original): {orig:.2%}")
            report.append(f"Semantic Density (Summary): {summ:.2%}")

        if 'fluency_score' in metrics:
            fluency = metrics['fluency_score']
            report.append(f"Fluency Score: {fluency:.2%}")

        if 'rouge_scores' in metrics:
            report.append("\nROUGE Scores:")
            rouge = metrics['rouge_scores']
            for metric_name, scores in rouge.items():
                report.append(f"\n  {metric_name}:")
                report.append(f"    Precision: {scores['precision']:.4f}")
                report.append(f"    Recall: {scores['recall']:.4f}")
                report.append(f"    F1: {scores['f1']:.4f}")

        if 'execution_time_seconds' in metrics:
            time_sec = metrics['execution_time_seconds']
            report.append(f"\nExecution Time: {time_sec:.4f} seconds")

        report.append("=" * 60)
        return "\n".join(report)

    @staticmethod
    def compare_summaries(original: str, summary1: str, summary2: str,
                         summary1_name: str = "Summary 1",
                         summary2_name: str = "Summary 2") -> str:
        """
        Compare two summaries on the same original text.

        Args:
            original: Original text
            summary1: First summary
            summary2: Second summary
            summary1_name: Name of first summary
            summary2_name: Name of second summary

        Returns:
            Comparison report
        """
        evaluator = SummaryEvaluator()

        metrics1 = evaluator.get_full_evaluation(original, summary1)
        metrics2 = evaluator.get_full_evaluation(original, summary2)

        report = []
        report.append("=" * 60)
        report.append("SUMMARY COMPARISON")
        report.append("=" * 60)

        report.append(f"\n{summary1_name}:")
        report.append(EvaluationReporter.format_metrics(metrics1))

        report.append(f"\n{summary2_name}:")
        report.append(EvaluationReporter.format_metrics(metrics2))

        return "\n".join(report)


def test_evaluation():
    """Test evaluation metrics."""
    reference = "The cat is sitting on the mat. The dog is playing in the yard."
    candidate = "The cat is on the mat. The dog plays in the yard."

    evaluator = SummaryEvaluator()

    # Test ROUGE scores
    rouge = evaluator.compute_rouge_scores(reference, candidate)
    
    print("ROUGE Scores:")
    for metric, scores in rouge.items():
        print(f"\n{metric}:")
        print(f"  Precision: {scores['precision']:.4f}")
        print(f"  Recall: {scores['recall']:.4f}")
        print(f"  F1: {scores['f1']:.4f}")

    # Test other metrics
    print(f"\nLexical Overlap: {evaluator.compute_lexical_overlap(reference, candidate):.4f}")
    print(f"Fluency Score: {evaluator.compute_fluency_score(candidate):.4f}")


if __name__ == "__main__":
    test_evaluation()