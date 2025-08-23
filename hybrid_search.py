import psycopg2
from psycopg2.extras import RealDictCursor
from openai import OpenAI
import os
from dotenv import load_dotenv
from typing import List, Dict, Any, Optional, Tuple
import logging
from contextlib import contextmanager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HybridSearchConfig:
    """Configuration class for hybrid search"""
    def __init__(self):
        load_dotenv()
        
        # OpenAI settings
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.embedding_model = "text-embedding-3-small"
        self.embedding_dimensions = 512
        
        # Database settings
        self.db_host = os.getenv("DB_HOST", "192.168.1.72")
        self.db_port = int(os.getenv("DB_PORT", 5430))
        self.db_name = os.getenv("DB_NAME", "media-radar")
        self.db_user = os.getenv("DB_USER", "mr_admin")
        self.db_password = os.getenv("DB_PASSWORD", "mr@postgress")
        
        # Search settings
        self.default_top_k = 5
        self.default_alpha = 0.5
        
        self._validate_config()
    
    def _validate_config(self):
        """Validate required configuration"""
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")

class HybridSearchEngine:
    """Hybrid search engine combining full-text and vector search"""
    
    def __init__(self, config: Optional[HybridSearchConfig] = None):
        self.config = config or HybridSearchConfig()
        self.client = OpenAI(api_key=self.config.openai_api_key)
        
    @contextmanager
    def get_db_connection(self):
        """Context manager for database connections"""
        conn = None
        try:
            conn = psycopg2.connect(
                host=self.config.db_host,
                port=self.config.db_port,
                dbname=self.config.db_name,
                user=self.config.db_user,
                password=self.config.db_password,
                cursor_factory=RealDictCursor
            )
            yield conn
        except psycopg2.Error as e:
            logger.error(f"Database connection error: {e}")
            raise
        finally:
            if conn:
                conn.close()
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for given text"""
        try:
            response = self.client.embeddings.create(
                model=self.config.embedding_model,
                input=text,
                dimensions=self.config.embedding_dimensions
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise
    
    def search(
        self, 
        query_text: str, 
        top_k: Optional[int] = None, 
        alpha: Optional[float] = None,
        include_scores: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining full-text and vector similarity
        
        Args:
            query_text: Search query
            top_k: Number of results to return
            alpha: Weight for semantic similarity (0..1), (1-alpha) for full-text
            include_scores: Whether to include similarity scores in results
            
        Returns:
            List of search results as dictionaries
        """
        top_k = top_k or self.config.default_top_k
        alpha = alpha if alpha is not None else self.config.default_alpha
        
        if not 0 <= alpha <= 1:
            raise ValueError("Alpha must be between 0 and 1")
        
        try:
            # Generate embedding for query
            query_embedding = self.generate_embedding(query_text)
            
            # Build SQL query
            sql_query = self._build_search_query(include_scores)
            query_params = self._build_query_params(
                query_text, query_embedding, alpha, top_k
            )
            
            # Execute search
            with self.get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql_query, query_params)
                    results = cur.fetchall()
            
            # Convert to list of dictionaries
            return [dict(row) for row in results]
            
        except Exception as e:
            logger.error(f"Search error: {e}")
            raise
    
    def _build_search_query(self, include_scores: bool) -> str:
        """Build the SQL query for hybrid search"""
        base_columns = """
            id,
            title,
            movie_year,
            rating,
            summary,
            genres,
            directors,
            cast_members
        """
        
        score_columns = """
            ts_rank(tsv, plainto_tsquery(%s)) AS text_score,
            1 - (embedding <=> %s::vector) AS vector_score,
            ( %s * (1 - (embedding <=> %s::vector)) +
              (1 - %s) * ts_rank(tsv, plainto_tsquery(%s)) ) AS hybrid_score
        """ if include_scores else ""
        
        return f"""
            SELECT
                {base_columns}
                {', ' + score_columns if include_scores else ''}
            FROM movies_app.movies
            WHERE tsv @@ plainto_tsquery(%s) OR embedding <=> %s::vector < 1
            ORDER BY ( %s * (1 - (embedding <=> %s::vector)) +
                      (1 - %s) * ts_rank(tsv, plainto_tsquery(%s)) ) DESC
            LIMIT %s;
        """
    
    def _build_query_params(
        self, 
        query_text: str, 
        query_embedding: List[float], 
        alpha: float, 
        top_k: int
    ) -> Tuple:
        """Build parameters for the SQL query"""
        return (
            query_text,  # for text_score ts_rank
            query_embedding,  # for vector_score
            alpha,  # for hybrid_score weight
            query_embedding,  # for hybrid_score vector part
            alpha,  # for hybrid_score weight (1-alpha)
            query_text,  # for hybrid_score text part
            query_text,  # for WHERE clause text search
            query_embedding,  # for WHERE clause vector search
            alpha,  # for ORDER BY hybrid score
            query_embedding,  # for ORDER BY vector part
            alpha,  # for ORDER BY weight (1-alpha)
            query_text,  # for ORDER BY text part
            top_k  # LIMIT
        )
    
    def print_results(
        self, 
        results: List[Dict[str, Any]], 
        query_text: str,
        show_details: bool = True
    ):
        """Print search results in a formatted way"""
        if not results:
            print(f"No results found for: \"{query_text}\"")
            return
        
        print(f"\nTop {len(results)} results for: \"{query_text}\"")
        print("-" * 80)
        
        for i, result in enumerate(results, 1):
            print(f"{i}. {result['title']} ({result['movie_year']}) | Rating: {result['rating']}")
            
            if show_details:
                # Show genres and directors
                genres = ', '.join(result.get('genres', []))
                directors = ', '.join(result.get('directors', []))
                
                print(f"   Genres: {genres}")
                print(f"   Directors: {directors}")
                
                # Show scores if available
                if 'hybrid_score' in result:
                    print(f"   Scores - Text: {result['text_score']:.4f}, "
                          f"Vector: {result['vector_score']:.4f}, "
                          f"Hybrid: {result['hybrid_score']:.4f}")
                
                # Show summary
                summary = result.get('summary', '')
                if summary:
                    summary_preview = summary[:120] + "..." if len(summary) > 120 else summary
                    print(f"   Summary: {summary_preview}")
            
            print()

def main():
    """Main function with example usage"""
    try:
        # Initialize search engine
        search_engine = HybridSearchEngine()
        
        # Example searches with different alpha values
        queries = [
            ("action movies", 0.8),  # More semantic weight
            ("funny revenge story", 0.5),  # Balanced
            ("family and relationships", 0.3),  # More text-based weight
            ("college love story", 0.6),
        ]
        
        for query, alpha in queries:
            print(f"\n{'='*80}")
            print(f"Searching: '{query}' (alpha={alpha})")
            print(f"{'='*80}")
            
            results = search_engine.search(
                query_text=query,
                top_k=5,
                alpha=alpha,
                include_scores=True
            )
            
            search_engine.print_results(results, query, show_details=True)
            
    except Exception as e:
        logger.error(f"Application error: {e}")
        raise

if __name__ == "__main__":
    main()
