"""
Adaptive Retrieval with Confidence Gating and Hierarchical UMLS-guided Queries

Novel contribution: Instead of always retrieving, this module estimates the
confidence of sensor readings and only triggers retrieval when readings are
ambiguous or fall in borderline clinical ranges. When retrieval is triggered,
it uses a hierarchical strategy: first ground sensor features in UMLS concepts,
then use those concepts to formulate targeted PubMed queries.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

from biorag.retrieval.retriever import BiomedicalRetriever, BiomedicalEmbedder
from biorag.retrieval.pubmed_client import PubMedClient
from biorag.retrieval.umls_client import UMLSClient
from biorag.data.preprocessing.features import create_text_summary

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Clinical reference ranges for confidence estimation
CLINICAL_RANGES = {
    "ecg": {
        "mean_hr": {
            "normal": (60, 100),
            "borderline_low": (50, 60),
            "borderline_high": (100, 110),
            "abnormal_low": (0, 50),
            "abnormal_high": (110, 300),
        },
        "sdnn": {
            "normal": (0.050, 0.200),
            "borderline_low": (0.020, 0.050),
            "abnormal_low": (0, 0.020),
        },
        "rmssd": {
            "normal": (0.020, 0.150),
            "borderline_low": (0.010, 0.020),
            "abnormal_low": (0, 0.010),
        },
    },
    "impedance": {
        "mean_impedance": {
            "normal": (400, 550),
            "borderline_low": (350, 400),
            "borderline_high": (550, 700),
            "abnormal_low": (0, 350),
            "abnormal_high": (700, 2000),
        },
        "mean_temperature": {
            "normal": (36.1, 37.2),
            "borderline_low": (35.5, 36.1),
            "borderline_high": (37.2, 37.8),
            "abnormal_low": (30, 35.5),
            "abnormal_high": (37.8, 42),
        },
    },
    "ppg": {
        "mean_pulse_rate": {
            "normal": (60, 100),
            "borderline_low": (50, 60),
            "borderline_high": (100, 110),
            "abnormal_low": (0, 50),
            "abnormal_high": (110, 300),
        },
    },
}


class ConfidenceEstimator:
    """
    Estimates confidence in sensor readings based on clinical reference ranges.

    Readings clearly within normal ranges get high confidence (no retrieval needed).
    Borderline or abnormal readings get low confidence (retrieval triggered).
    """

    def __init__(self, clinical_ranges: Optional[Dict] = None):
        self.clinical_ranges = clinical_ranges or CLINICAL_RANGES

    def estimate(self, sensor_features: Dict, sensor_type: str) -> Dict:
        """
        Estimate confidence for sensor features.

        Returns:
            Dict with:
                - overall_confidence: float 0-1 (1 = clearly normal, 0 = clearly abnormal)
                - feature_confidences: per-feature confidence scores
                - ambiguous_features: list of features in borderline ranges
                - abnormal_features: list of features in abnormal ranges
                - retrieval_recommended: bool
        """
        ranges = self.clinical_ranges.get(sensor_type, {})

        if not ranges:
            # Unknown sensor type — always retrieve
            return {
                "overall_confidence": 0.0,
                "feature_confidences": {},
                "ambiguous_features": [],
                "abnormal_features": [],
                "retrieval_recommended": True,
                "reason": f"No clinical ranges for sensor type: {sensor_type}",
            }

        feature_confidences = {}
        ambiguous_features = []
        abnormal_features = []

        for feature_name, feature_ranges in ranges.items():
            value = sensor_features.get(feature_name)
            if value is None:
                continue

            # Check which range the value falls in
            if "normal" in feature_ranges:
                low, high = feature_ranges["normal"]
                if low <= value <= high:
                    # Compute confidence based on distance from range edges
                    range_width = high - low
                    center = (low + high) / 2
                    distance_from_center = abs(value - center)
                    # Higher confidence when closer to center
                    confidence = 1.0 - (distance_from_center / (range_width / 2))
                    confidence = max(0.5, confidence)  # At least 0.5 if in normal range
                    feature_confidences[feature_name] = confidence
                    continue

            # Check borderline ranges
            is_borderline = False
            for range_name, (low, high) in feature_ranges.items():
                if "borderline" in range_name and low <= value <= high:
                    feature_confidences[feature_name] = 0.3
                    ambiguous_features.append(
                        {
                            "feature": feature_name,
                            "value": value,
                            "range": range_name,
                            "bounds": (low, high),
                        }
                    )
                    is_borderline = True
                    break

            if is_borderline:
                continue

            # Check abnormal ranges
            for range_name, (low, high) in feature_ranges.items():
                if "abnormal" in range_name and low <= value <= high:
                    feature_confidences[feature_name] = 0.1
                    abnormal_features.append(
                        {
                            "feature": feature_name,
                            "value": value,
                            "range": range_name,
                            "bounds": (low, high),
                        }
                    )
                    break

        # Overall confidence is the minimum across features
        if feature_confidences:
            overall_confidence = min(feature_confidences.values())
        else:
            overall_confidence = 0.0

        # Recommend retrieval if any feature is borderline or abnormal
        retrieval_recommended = (
            len(ambiguous_features) > 0
            or len(abnormal_features) > 0
            or overall_confidence < 0.5
        )

        return {
            "overall_confidence": float(overall_confidence),
            "feature_confidences": feature_confidences,
            "ambiguous_features": ambiguous_features,
            "abnormal_features": abnormal_features,
            "retrieval_recommended": retrieval_recommended,
            "reason": self._generate_reason(
                ambiguous_features, abnormal_features, overall_confidence
            ),
        }

    def _generate_reason(
        self, ambiguous: List[Dict], abnormal: List[Dict], confidence: float
    ) -> str:
        if abnormal:
            features = [f["feature"] for f in abnormal]
            return f"Abnormal readings detected in: {', '.join(features)}"
        elif ambiguous:
            features = [f["feature"] for f in ambiguous]
            return f"Borderline readings in: {', '.join(features)}"
        elif confidence >= 0.7:
            return "All readings clearly within normal ranges"
        else:
            return "Insufficient data for confident assessment"


class HierarchicalQueryFormulator:
    """
    Formulates retrieval queries using a hierarchical strategy:
    1. Ground sensor features in UMLS concepts
    2. Use UMLS relationships to expand the query
    3. Formulate targeted PubMed queries using concept-enriched terms
    """

    # Mapping from sensor features to UMLS-searchable medical terms
    FEATURE_TO_CONCEPT = {
        "ecg": {
            "mean_hr": ["heart rate", "cardiac frequency"],
            "sdnn": ["heart rate variability", "autonomic function"],
            "rmssd": ["parasympathetic activity", "vagal tone"],
            "pnn50": ["heart rate variability", "autonomic modulation"],
        },
        "impedance": {
            "mean_impedance": ["bioelectrical impedance", "tissue conductivity"],
            "mean_temperature": ["body temperature", "thermoregulation"],
            "impedance_trend": ["impedance change", "fluid balance"],
            "temperature_trend": ["temperature change", "metabolic rate"],
        },
        "ppg": {
            "mean_pulse_rate": ["pulse rate", "peripheral perfusion"],
            "pulse_sdnn": ["pulse rate variability", "cardiovascular function"],
            "mean_amplitude": ["perfusion index", "blood volume"],
        },
    }

    # Context-specific query refinements based on abnormality direction
    ABNORMALITY_CONTEXT = {
        "mean_hr": {
            "high": "tachycardia elevated heart rate",
            "low": "bradycardia low heart rate",
        },
        "mean_impedance": {
            "high": "dehydration high impedance reduced hydration",
            "low": "overhydration edema low impedance fluid overload",
        },
        "mean_temperature": {
            "high": "hyperthermia fever elevated temperature",
            "low": "hypothermia low body temperature",
        },
        "mean_pulse_rate": {
            "high": "tachycardia elevated pulse rate",
            "low": "bradycardia low pulse rate",
        },
    }

    def __init__(self, umls_client: Optional[UMLSClient] = None):
        self.umls_client = umls_client

    def formulate_queries(
        self, sensor_features: Dict, sensor_type: str, confidence_result: Dict
    ) -> List[str]:
        """
        Generate hierarchical queries based on confidence analysis.

        Args:
            sensor_features: Extracted features
            sensor_type: Sensor type
            confidence_result: Output from ConfidenceEstimator

        Returns:
            List of queries ordered by specificity (most specific first)
        """
        queries = []

        # Level 1: Specific queries for abnormal/ambiguous features
        for feature_info in confidence_result.get("abnormal_features", []):
            query = self._build_specific_query(feature_info, sensor_type)
            if query:
                queries.append(query)

        for feature_info in confidence_result.get("ambiguous_features", []):
            query = self._build_specific_query(feature_info, sensor_type)
            if query:
                queries.append(query)

        # Level 2: UMLS concept-enriched queries
        if self.umls_client:
            umls_queries = self._build_umls_enriched_queries(
                sensor_features, sensor_type, confidence_result
            )
            queries.extend(umls_queries)

        # Level 3: Broad contextual query (fallback)
        broad_query = self._build_broad_query(sensor_features, sensor_type)
        queries.append(broad_query)

        # Deduplicate while preserving order
        seen = set()
        unique_queries = []
        for q in queries:
            if q not in seen:
                seen.add(q)
                unique_queries.append(q)

        return unique_queries

    def _build_specific_query(
        self, feature_info: Dict, sensor_type: str
    ) -> Optional[str]:
        """Build a specific query for an abnormal/borderline feature."""
        feature_name = feature_info["feature"]
        value = feature_info["value"]
        range_name = feature_info["range"]

        # Determine direction
        direction = "high" if "high" in range_name else "low"

        # Get abnormality context
        context = self.ABNORMALITY_CONTEXT.get(feature_name, {}).get(direction, "")

        # Get concept terms
        concepts = self.FEATURE_TO_CONCEPT.get(sensor_type, {}).get(feature_name, [])

        if concepts or context:
            parts = concepts[:2] + [context] if context else concepts
            return " ".join(parts) + f" non-invasive sensor monitoring"

        return None

    def _build_umls_enriched_queries(
        self, sensor_features: Dict, sensor_type: str, confidence_result: Dict
    ) -> List[str]:
        """Use UMLS to expand and enrich queries with related concepts."""
        queries = []

        # Get UMLS concepts for the problematic features
        problem_features = confidence_result.get(
            "abnormal_features", []
        ) + confidence_result.get("ambiguous_features", [])

        for feature_info in problem_features[:3]:  # Limit to top 3
            feature_name = feature_info["feature"]
            concepts = self.FEATURE_TO_CONCEPT.get(sensor_type, {}).get(
                feature_name, []
            )

            for concept_term in concepts[:1]:  # Use primary concept
                umls_results = self.umls_client.search_concepts(
                    concept_term, search_type="words", max_results=3
                )

                if umls_results:
                    # Use UMLS concept names to build enriched query
                    concept_names = [r["name"] for r in umls_results[:2]]
                    enriched_query = (
                        " ".join(concept_names) + " clinical assessment sensor data"
                    )
                    queries.append(enriched_query)

        return queries

    def _build_broad_query(self, sensor_features: Dict, sensor_type: str) -> str:
        """Build a broad contextual query as fallback."""
        summary = create_text_summary(sensor_features, sensor_type)

        type_context = {
            "ecg": "electrocardiogram cardiac monitoring",
            "ppg": "photoplethysmography cardiovascular assessment",
            "impedance": "bioelectrical impedance body composition hydration",
        }

        context = type_context.get(sensor_type, "physiological monitoring")
        return f"{summary} {context}"


class AdaptiveRetriever:
    """
    Novel adaptive retrieval system that combines:
    1. Confidence-based gating (skip retrieval when readings are clearly normal)
    2. Hierarchical query formulation (UMLS concepts → targeted PubMed queries)
    3. Multi-level retrieval with relevance fusion

    This differs from standard RAG by being sensor-aware and selective,
    reducing noise from irrelevant retrievals and improving precision.
    """

    def __init__(
        self,
        base_retriever: BiomedicalRetriever,
        confidence_estimator: Optional[ConfidenceEstimator] = None,
        query_formulator: Optional[HierarchicalQueryFormulator] = None,
        confidence_threshold: float = 0.7,
        always_retrieve: bool = False,
    ):
        """
        Args:
            base_retriever: Underlying retrieval system
            confidence_estimator: Sensor confidence estimator
            query_formulator: Hierarchical query builder
            confidence_threshold: Threshold above which retrieval is skipped
            always_retrieve: Override to always retrieve (for ablation studies)
        """
        self.base_retriever = base_retriever
        self.confidence_estimator = confidence_estimator or ConfidenceEstimator()
        self.query_formulator = query_formulator or HierarchicalQueryFormulator(
            umls_client=base_retriever.umls_client
        )
        self.confidence_threshold = confidence_threshold
        self.always_retrieve = always_retrieve

    def retrieve(
        self, sensor_features: Dict, sensor_type: str, force_retrieve: bool = False
    ) -> Dict:
        """
        Adaptively retrieve biomedical knowledge.

        Returns:
            Dict with:
                - documents: List of retrieved documents
                - confidence: Confidence assessment
                - retrieval_performed: bool
                - queries_used: List of queries
        """
        # Step 1: Estimate confidence
        confidence_result = self.confidence_estimator.estimate(
            sensor_features, sensor_type
        )

        logger.info(
            f"Confidence: {confidence_result['overall_confidence']:.2f} | "
            f"Retrieval recommended: {confidence_result['retrieval_recommended']} | "
            f"Reason: {confidence_result['reason']}"
        )

        # Step 2: Decide whether to retrieve
        should_retrieve = (
            force_retrieve
            or self.always_retrieve
            or confidence_result["retrieval_recommended"]
            or confidence_result["overall_confidence"] < self.confidence_threshold
        )

        if not should_retrieve:
            logger.info("Skipping retrieval — readings clearly within normal ranges")
            return {
                "documents": [],
                "confidence": confidence_result,
                "retrieval_performed": False,
                "queries_used": [],
                "reason": "High confidence — retrieval not needed",
            }

        # Step 3: Formulate hierarchical queries
        queries = self.query_formulator.formulate_queries(
            sensor_features, sensor_type, confidence_result
        )

        logger.info(f"Generated {len(queries)} hierarchical queries")

        # Step 4: Execute multi-query retrieval with relevance fusion
        all_documents = []
        seen_texts = set()

        for i, query in enumerate(queries[:3]):  # Limit to top 3 queries
            logger.info(f"Query {i+1}: {query[:80]}...")

            # Retrieve from PubMed using this specific query
            if self.base_retriever.pubmed_client:
                articles = self.base_retriever.pubmed_client.retrieve(
                    query, max_results=self.base_retriever.top_k
                )

                for article in articles:
                    text = article.get("text", "")
                    if text and text not in seen_texts:
                        seen_texts.add(text)
                        all_documents.append(
                            {
                                "text": text,
                                "source": "PubMed",
                                "pmid": article.get("pmid", ""),
                                "title": article.get("title", ""),
                                "query_level": i,
                                "query": query,
                            }
                        )

        # Add UMLS concepts
        if self.base_retriever.umls_client:
            for feature_info in confidence_result.get("abnormal_features", [])[:2]:
                concepts = self.query_formulator.FEATURE_TO_CONCEPT.get(
                    sensor_type, {}
                ).get(feature_info["feature"], [])

                for concept_term in concepts[:1]:
                    umls_results = self.base_retriever.umls_client.search_concepts(
                        concept_term, max_results=3
                    )
                    for concept in umls_results:
                        text = f"{concept['name']} (CUI: {concept['cui']})"
                        if text not in seen_texts:
                            seen_texts.add(text)
                            all_documents.append(
                                {
                                    "text": text,
                                    "source": "UMLS",
                                    "cui": concept["cui"],
                                    "semantic_types": concept.get("semantic_types", []),
                                }
                            )

        # Step 5: Re-rank by embedding similarity
        if all_documents and self.base_retriever.embedder:
            documents = self._rerank_documents(
                all_documents, sensor_features, sensor_type
            )
        else:
            documents = all_documents

        logger.info(f"Adaptive retrieval returned {len(documents)} documents")

        return {
            "documents": documents,
            "confidence": confidence_result,
            "retrieval_performed": True,
            "queries_used": queries[:3],
            "reason": confidence_result["reason"],
        }

    def _rerank_documents(
        self, documents: List[Dict], sensor_features: Dict, sensor_type: str
    ) -> List[Dict]:
        """Re-rank retrieved documents by embedding similarity to sensor context."""
        import faiss

        # Embed all documents
        texts = [doc["text"] for doc in documents]
        doc_embeddings = self.base_retriever.embedder.embed(texts)

        # Create query from sensor context
        query_text = create_text_summary(sensor_features, sensor_type)
        query_embedding = self.base_retriever.embedder.embed([query_text])

        # Build FAISS index and search
        dim = doc_embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(doc_embeddings)

        k = min(self.base_retriever.top_k, len(documents))
        similarities, indices = index.search(query_embedding, k)

        # Return ranked documents with similarity scores
        ranked = []
        for sim, idx in zip(similarities[0], indices[0]):
            if sim >= self.base_retriever.similarity_threshold:
                doc = documents[idx].copy()
                doc["similarity"] = float(sim)
                ranked.append(doc)

        return ranked
