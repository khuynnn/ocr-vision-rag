from typing import List, Dict, Any
from rank_bm25 import BM25Okapi

class BM25Searcher:
    """BM25 lexical searcher over document chunks."""
    
    def __init__(self, chunks: List[Dict[str, Any]]):
        self.chunks = chunks
        self.corpus_tokens = [c["text"].lower().split() for c in chunks]
        self.bm25 = BM25Okapi(self.corpus_tokens) if self.corpus_tokens else None

    def search(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        """Search top_k chunks by BM25 score."""
        if not self.bm25 or not self.chunks:
            return []
        
        query_tokens = query.lower().split()
        scores = self.bm25.get_scores(query_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results = []
        for idx in top_indices:
            item = dict(self.chunks[idx])
            item["score"] = float(scores[idx])
            results.append(item)
        return results
