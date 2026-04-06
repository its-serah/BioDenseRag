"""
Evaluation metrics for RAG-enhanced biomedical reasoning
"""

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from typing import List, Dict, Optional
import re
from collections import Counter


def compute_classification_metrics(
    y_true: List[str],
    y_pred: List[str],
    labels: Optional[List[str]] = None
) -> Dict:
    """
    Compute classification metrics
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        labels: List of label names
    
    Returns:
        Dict of metrics
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average='weighted', zero_division=0
    )
    
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'confusion_matrix': cm.tolist() if labels else cm.tolist(),
        'support': support.tolist() if hasattr(support, 'tolist') else support
    }


def extract_classification_from_response(
    response: str,
    categories: List[str]
) -> Optional[str]:
    """
    Extract classification label from LLM response
    
    Args:
        response: LLM response text
        categories: List of valid categories
    
    Returns:
        Extracted category or None
    """
    response_lower = response.lower()
    
    # Look for explicit classification markers
    classification_patterns = [
        r'classification[:\s]+([^\n\.]+)',
        r'predicted class[:\s]+([^\n\.]+)',
        r'category[:\s]+([^\n\.]+)',
        r'\*\*classification:\*\*\s+([^\n]+)',
    ]
    
    for pattern in classification_patterns:
        match = re.search(pattern, response_lower)
        if match:
            predicted = match.group(1).strip()
            # Check if it matches any category
            for cat in categories:
                if cat.lower() in predicted:
                    return cat
    
    # Fallback: check if any category appears in response
    for cat in categories:
        if cat.lower() in response_lower:
            return cat
    
    return None


def compute_hallucination_score(
    response: str,
    retrieved_docs: List[Dict],
    sensor_features: Dict
) -> Dict:
    """
    Compute hallucination score based on knowledge grounding
    
    Args:
        response: LLM response
        retrieved_docs: Retrieved knowledge documents
        sensor_features: Sensor features (ground truth)
    
    Returns:
        Dict with hallucination metrics
    """
    # Extract all text from retrieved docs
    knowledge_text = " ".join([doc.get('text', '') for doc in retrieved_docs]).lower()
    response_lower = response.lower()
    
    # Tokenize response into sentences
    sentences = re.split(r'[.!?]+', response)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    
    if not sentences:
        return {'hallucination_score': 0.0, 'grounded_sentences': 0, 'total_sentences': 0}
    
    # Check how many sentences contain terms from knowledge base
    grounded_count = 0
    for sentence in sentences:
        sent_lower = sentence.lower()
        # Check for overlap with knowledge
        words = set(sent_lower.split())
        knowledge_words = set(knowledge_text.split())
        overlap = len(words & knowledge_words) / max(len(words), 1)
        if overlap > 0.2:  # At least 20% word overlap
            grounded_count += 1
    
    grounding_ratio = grounded_count / len(sentences)
    hallucination_score = 1.0 - grounding_ratio
    
    return {
        'hallucination_score': float(hallucination_score),
        'grounded_sentences': int(grounded_count),
        'total_sentences': int(len(sentences)),
        'grounding_ratio': float(grounding_ratio)
    }


def compute_consistency_score(
    responses: List[str],
    same_input: bool = True
) -> float:
    """
    Compute consistency across multiple responses
    
    Args:
        responses: List of response strings
        same_input: Whether responses are for the same input
    
    Returns:
        Consistency score (0-1)
    """
    if len(responses) < 2:
        return 1.0
    
    # Extract key terms from each response
    term_sets = []
    for resp in responses:
        # Extract capitalized terms and medical terms
        terms = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', resp)
        terms.extend(re.findall(r'\b\d+\.?\d*\s*(?:BPM|Hz|Ω|°C|ms|s)\b', resp))
        term_sets.append(set(terms))
    
    # Compute pairwise Jaccard similarity
    similarities = []
    for i in range(len(term_sets)):
        for j in range(i+1, len(term_sets)):
            intersection = len(term_sets[i] & term_sets[j])
            union = len(term_sets[i] | term_sets[j])
            if union > 0:
                similarities.append(intersection / union)
    
    if not similarities:
        return 0.0
    
    return float(np.mean(similarities))


def evaluate_pipeline(
    results: List[Dict],
    ground_truth: Optional[List[str]] = None,
    categories: Optional[List[str]] = None
) -> Dict:
    """
    Comprehensive evaluation of pipeline results
    
    Args:
        results: List of reasoning results from pipeline
        ground_truth: Optional ground truth labels
        categories: Optional list of categories for classification
    
    Returns:
        Dict of evaluation metrics
    """
    metrics = {}
    
    # Classification metrics (if ground truth provided)
    if ground_truth and categories:
        predictions = []
        for result in results:
            pred = extract_classification_from_response(
                result['response'],
                categories
            )
            predictions.append(pred if pred else 'unknown')
        
        metrics['classification'] = compute_classification_metrics(
            ground_truth,
            predictions,
            labels=categories
        )
    
    # Hallucination scores
    hallucination_scores = []
    for result in results:
        hall_metrics = compute_hallucination_score(
            result['response'],
            result.get('retrieved_docs', []),
            result.get('sensor_features', {})
        )
        hallucination_scores.append(hall_metrics['hallucination_score'])
    
    metrics['hallucination'] = {
        'mean': float(np.mean(hallucination_scores)),
        'std': float(np.std(hallucination_scores)),
        'median': float(np.median(hallucination_scores))
    }
    
    # Response length statistics
    response_lengths = [len(r['response'].split()) for r in results]
    metrics['response_length'] = {
        'mean': float(np.mean(response_lengths)),
        'std': float(np.std(response_lengths)),
        'min': int(np.min(response_lengths)),
        'max': int(np.max(response_lengths))
    }
    
    # Retrieval statistics (if available)
    if results and 'retrieved_docs' in results[0]:
        num_docs_retrieved = [len(r.get('retrieved_docs', [])) for r in results]
        metrics['retrieval'] = {
            'mean_docs': float(np.mean(num_docs_retrieved)),
            'std_docs': float(np.std(num_docs_retrieved))
        }
    
    return metrics
