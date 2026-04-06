"""
Prompt templates for knowledge-augmented LLM reasoning
"""

from typing import Dict, List


SENSOR_FIRST_TEMPLATE = """You are a biomedical AI assistant analyzing sensor data from health monitoring devices.

## Sensor Data
{sensor_summary}

## Biomedical Knowledge
{retrieved_knowledge}

## Task
Based on the sensor readings and the biomedical knowledge provided above, answer the following question:

{question}

Provide a detailed, evidence-based response. Cite specific facts from the biomedical knowledge when relevant.

Response:"""


KNOWLEDGE_FIRST_TEMPLATE = """You are a biomedical AI assistant with access to scientific literature and medical terminology.

## Biomedical Knowledge
{retrieved_knowledge}

## Sensor Data
{sensor_summary}

## Task
{question}

Analyze the sensor data in light of the biomedical knowledge above. Provide a reasoned explanation grounded in the scientific literature.

Response:"""


MIXED_TEMPLATE = """You are a biomedical AI assistant analyzing physiological sensor data.

**Sensor Readings:**
{sensor_summary}

**Relevant Biomedical Knowledge:**
{retrieved_knowledge}

**Question:** {question}

**Instructions:** 
- Interpret the sensor data using the biomedical knowledge provided
- Explain what physiological state or condition the readings suggest
- Justify your reasoning with specific references to the knowledge base
- If the data is ambiguous or insufficient, state this clearly

**Analysis:**"""


BASELINE_TEMPLATE = """You are a biomedical AI assistant analyzing sensor data from health monitoring devices.

## Sensor Data
{sensor_summary}

## Task
{question}

Based solely on the sensor readings above, provide your analysis and reasoning.

Response:"""


BASELINE_PLUS_TEMPLATE = """You are a biomedical AI assistant with general medical knowledge.

## Sensor Data
{sensor_summary}

## General Medical Context
{generic_context}

## Task
{question}

Analyze the sensor data using your general medical knowledge.

Response:"""


CLASSIFICATION_TEMPLATE = """You are a biomedical AI assistant performing physiological state classification.

**Sensor Readings:**
{sensor_summary}

**Biomedical Knowledge:**
{retrieved_knowledge}

**Task:** Classify the physiological state based on the sensor data. Choose from the following categories:
{categories}

**Instructions:**
1. Analyze the sensor readings
2. Consider the biomedical knowledge provided
3. Select the most appropriate category
4. Provide your reasoning

**Classification:** [Your answer here]

**Reasoning:**"""


def format_sensor_summary(sensor_features: Dict, sensor_type: str) -> str:
    """
    Format sensor features into readable text
    
    Args:
        sensor_features: Dictionary of extracted features
        sensor_type: Type of sensor
    
    Returns:
        Formatted string
    """
    from biorag.data.preprocessing.features import create_text_summary
    return create_text_summary(sensor_features, sensor_type)


def format_retrieved_knowledge(documents: List[Dict], max_docs: int = 5) -> str:
    """
    Format retrieved documents into prompt context
    
    Args:
        documents: List of retrieved document dicts
        max_docs: Maximum number of documents to include
    
    Returns:
        Formatted knowledge string
    """
    if not documents:
        return "No relevant biomedical knowledge retrieved."
    
    formatted = []
    for i, doc in enumerate(documents[:max_docs], 1):
        source = doc.get('source', 'Unknown')
        text = doc.get('text', '')
        similarity = doc.get('similarity', 0.0)
        
        if source == 'PubMed':
            title = doc.get('title', 'Untitled')
            pmid = doc.get('pmid', '')
            formatted.append(f"[{i}] {title} (PMID: {pmid}, Relevance: {similarity:.2f})\n{text[:500]}...")
        elif source == 'UMLS':
            cui = doc.get('cui', '')
            formatted.append(f"[{i}] {text} (Relevance: {similarity:.2f})")
        else:
            formatted.append(f"[{i}] {text} (Relevance: {similarity:.2f})")
    
    return "\n\n".join(formatted)


def get_generic_medical_context(sensor_type: str) -> str:
    """Get generic medical context for baseline+ experiments"""
    contexts = {
        'ecg': (
            "An electrocardiogram (ECG) measures the electrical activity of the heart. "
            "Normal resting heart rate for adults is 60-100 BPM. Heart rate variability (HRV) "
            "reflects autonomic nervous system activity. High HRV generally indicates good cardiovascular health."
        ),
        'ppg': (
            "Photoplethysmography (PPG) is an optical technique that measures blood volume changes. "
            "It is commonly used to measure pulse rate and assess peripheral perfusion. "
            "Normal resting pulse rate for adults is 60-100 BPM."
        ),
        'impedance': (
            "Bioelectrical impedance is affected by body composition, hydration status, and tissue conductivity. "
            "Higher impedance generally indicates lower hydration or higher body fat percentage. "
            "Normal body temperature for adults is approximately 36.5-37.5°C."
        )
    }
    return contexts.get(sensor_type, "General physiological monitoring data.")


def build_prompt(
    sensor_features: Dict,
    sensor_type: str,
    retrieved_docs: List[Dict],
    question: str,
    style: str = "mixed"
) -> str:
    """
    Build complete prompt from components
    
    Args:
        sensor_features: Sensor feature dict
        sensor_type: Type of sensor
        retrieved_docs: Retrieved knowledge documents
        question: Task question
        style: Prompt style ('sensor_first', 'knowledge_first', 'mixed', 'baseline', 'baseline_plus')
    
    Returns:
        Complete prompt string
    """
    sensor_summary = format_sensor_summary(sensor_features, sensor_type)
    
    if style == 'baseline':
        return BASELINE_TEMPLATE.format(
            sensor_summary=sensor_summary,
            question=question
        )
    
    elif style == 'baseline_plus':
        generic_context = get_generic_medical_context(sensor_type)
        return BASELINE_PLUS_TEMPLATE.format(
            sensor_summary=sensor_summary,
            generic_context=generic_context,
            question=question
        )
    
    # RAG styles
    retrieved_knowledge = format_retrieved_knowledge(retrieved_docs)
    
    if style == 'sensor_first':
        template = SENSOR_FIRST_TEMPLATE
    elif style == 'knowledge_first':
        template = KNOWLEDGE_FIRST_TEMPLATE
    else:  # 'mixed'
        template = MIXED_TEMPLATE
    
    return template.format(
        sensor_summary=sensor_summary,
        retrieved_knowledge=retrieved_knowledge,
        question=question
    )
