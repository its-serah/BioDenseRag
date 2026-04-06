"""
PubMed E-utilities API client for retrieving biomedical literature
"""

from Bio import Entrez
import time
from typing import List, Dict, Optional
import logging
from pathlib import Path
import json
import hashlib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PubMedClient:
    """
    Client for PubMed E-utilities API using Biopython
    """
    
    def __init__(
        self,
        email: str,
        api_key: Optional[str] = None,
        cache_dir: Optional[str] = None
    ):
        """
        Args:
            email: Email for NCBI E-utilities (required)
            api_key: Optional API key for higher rate limits
            cache_dir: Directory for caching results
        """
        Entrez.email = email
        if api_key:
            Entrez.api_key = api_key
        
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_cache_path(self, query: str, max_results: int) -> Optional[Path]:
        """Generate cache file path for a query"""
        if not self.cache_dir:
            return None
        cache_key = hashlib.md5(f"{query}_{max_results}".encode()).hexdigest()
        return self.cache_dir / f"{cache_key}.json"
    
    def search(
        self,
        query: str,
        max_results: int = 10,
        use_cache: bool = True
    ) -> List[str]:
        """
        Search PubMed for articles matching query
        
        Args:
            query: Search query string
            max_results: Maximum number of PMIDs to return
            use_cache: Use cached results if available
        
        Returns:
            List of PubMed IDs (PMIDs)
        """
        # Check cache
        cache_path = self._get_cache_path(query, max_results)
        if use_cache and cache_path and cache_path.exists():
            logger.info(f"Loading cached search results for: {query}")
            with open(cache_path, 'r') as f:
                cached = json.load(f)
                return cached['pmids']
        
        try:
            logger.info(f"Searching PubMed: {query}")
            handle = Entrez.esearch(
                db='pubmed',
                term=query,
                retmax=max_results,
                sort='relevance'
            )
            record = Entrez.read(handle)
            handle.close()
            
            pmids = record['IdList']
            
            # Cache results
            if cache_path:
                with open(cache_path, 'w') as f:
                    json.dump({'query': query, 'pmids': pmids}, f)
            
            time.sleep(0.34)  # Rate limiting: max 3 requests/second without API key
            return pmids
            
        except Exception as e:
            logger.error(f"Error searching PubMed: {e}")
            return []
    
    def fetch_abstracts(
        self,
        pmids: List[str],
        batch_size: int = 100
    ) -> List[Dict]:
        """
        Fetch article abstracts for given PMIDs
        
        Args:
            pmids: List of PubMed IDs
            batch_size: Number of articles to fetch per request
        
        Returns:
            List of dicts with article metadata and abstracts
        """
        if not pmids:
            return []
        
        articles = []
        
        # Process in batches
        for i in range(0, len(pmids), batch_size):
            batch = pmids[i:i+batch_size]
            
            try:
                logger.info(f"Fetching {len(batch)} abstracts (batch {i//batch_size + 1})")
                handle = Entrez.efetch(
                    db='pubmed',
                    id=batch,
                    retmode='xml'
                )
                records = Entrez.read(handle)
                handle.close()
                
                # Parse records
                for record in records['PubmedArticle']:
                    try:
                        article_data = record['MedlineCitation']['Article']
                        pmid = str(record['MedlineCitation']['PMID'])
                        
                        # Extract title
                        title = article_data.get('ArticleTitle', '')
                        
                        # Extract abstract
                        abstract = ''
                        if 'Abstract' in article_data:
                            abstract_texts = article_data['Abstract'].get('AbstractText', [])
                            if isinstance(abstract_texts, list):
                                abstract = ' '.join([str(text) for text in abstract_texts])
                            else:
                                abstract = str(abstract_texts)
                        
                        # Extract authors
                        authors = []
                        if 'AuthorList' in article_data:
                            for author in article_data['AuthorList']:
                                if 'LastName' in author and 'Initials' in author:
                                    authors.append(f"{author['LastName']} {author['Initials']}")
                        
                        # Extract journal and year
                        journal = article_data.get('Journal', {}).get('Title', '')
                        year = article_data.get('Journal', {}).get('JournalIssue', {}).get('PubDate', {}).get('Year', '')
                        
                        articles.append({
                            'pmid': pmid,
                            'title': title,
                            'abstract': abstract,
                            'authors': authors,
                            'journal': journal,
                            'year': year,
                            'text': f"{title}. {abstract}"  # Combined text for embedding
                        })
                    
                    except Exception as e:
                        logger.warning(f"Error parsing article: {e}")
                        continue
                
                time.sleep(0.34)  # Rate limiting
                
            except Exception as e:
                logger.error(f"Error fetching batch: {e}")
                continue
        
        return articles
    
    def retrieve(
        self,
        query: str,
        max_results: int = 10,
        use_cache: bool = True
    ) -> List[Dict]:
        """
        Search and fetch abstracts in one call
        
        Args:
            query: Search query
            max_results: Maximum number of articles
            use_cache: Use cached results
        
        Returns:
            List of article dicts with abstracts
        """
        pmids = self.search(query, max_results=max_results, use_cache=use_cache)
        if not pmids:
            logger.warning(f"No results found for query: {query}")
            return []
        
        articles = self.fetch_abstracts(pmids)
        return articles
