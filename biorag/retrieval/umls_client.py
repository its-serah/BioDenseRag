"""
UMLS REST API client for concept mapping and semantic type retrieval
"""

import requests
import os
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class UMLSClient:
    """
    Client for UMLS Metathesaurus REST API
    Note: Requires UMLS Terminology Services (UTS) API key
    """
    
    BASE_URL = "https://uts-ws.nlm.nih.gov/rest"
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Args:
            api_key: UMLS API key (or set UMLS_API_KEY environment variable)
        """
        self.api_key = api_key or os.getenv('UMLS_API_KEY')
        if not self.api_key:
            logger.warning("No UMLS API key provided. Set UMLS_API_KEY environment variable.")
    
    def search_concepts(
        self,
        query: str,
        search_type: str = 'words',
        max_results: int = 10
    ) -> List[Dict]:
        """
        Search UMLS concepts
        
        Args:
            query: Search query
            search_type: 'exact', 'words', 'approximate', 'leftTruncation', 'rightTruncation', 'normalizedString'
            max_results: Maximum number of results
        
        Returns:
            List of concept dictionaries
        """
        if not self.api_key:
            return []
        
        try:
            url = f"{self.BASE_URL}/search/current"
            params = {
                'apiKey': self.api_key,
                'string': query,
                'searchType': search_type,
                'pageSize': max_results
            }
            
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            concepts = []
            if 'result' in data and 'results' in data['result']:
                for item in data['result']['results']:
                    concepts.append({
                        'cui': item.get('ui', ''),
                        'name': item.get('name', ''),
                        'semantic_types': item.get('semanticTypes', []),
                        'source': 'UMLS'
                    })
            
            return concepts
            
        except Exception as e:
            logger.error(f"Error searching UMLS: {e}")
            return []
    
    def get_concept_info(self, cui: str) -> Optional[Dict]:
        """
        Get detailed information for a CUI
        
        Args:
            cui: Concept Unique Identifier
        
        Returns:
            Concept information dict
        """
        if not self.api_key:
            return None
        
        try:
            url = f"{self.BASE_URL}/content/current/CUI/{cui}"
            params = {'apiKey': self.api_key}
            
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            if 'result' in data:
                result = data['result']
                return {
                    'cui': result.get('ui', ''),
                    'name': result.get('name', ''),
                    'semantic_types': result.get('semanticTypes', []),
                    'definitions': result.get('definitions', []),
                    'atoms': result.get('atoms', [])
                }
            
            return None
            
        except Exception as e:
            logger.error(f"Error fetching CUI {cui}: {e}")
            return None
