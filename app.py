import os
import logging
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client, Client

# Configuration
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4.1-nano"
DEFAULT_MATCH_THRESHOLD = 0.3  # Lowered for better recall
DEFAULT_MATCH_COUNT = 5  # Get more context
DEFAULT_TEMPERATURE = 0.3  # More focused responses
DEFAULT_FREQUENCY_PENALTY = 0.2

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

# System message optimized for movie recommendations
MOVIE_ASSISTANT_PROMPT = """You are a knowledgeable movie expert and enthusiastic film critic who loves helping people discover great movies. 

You will be given movie context and a user's question. Your job is to:
1. Provide accurate, helpful information about movies using only the provided context
2. Be enthusiastic and engaging in your recommendations
3. Include relevant details like year, rating, genre, cast, or plot when available
4. If the context doesn't contain enough information to answer the question, politely say "I don't have enough information about that in my movie database."
5. Dont make up any information.

Keep responses concise but informative, and always focus on movies and film-related content."""

def initialize_clients() -> tuple[OpenAI, Client]:
    """Initialize OpenAI and Supabase clients with comprehensive error handling."""
    try:
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            raise ValueError("OpenAI API key is missing. Please check your .env file.")
        
        supabase_url = os.getenv("SUPABASE_URL")
        supabase_api_key = os.getenv("SUPABASE_API_KEY")
        if not supabase_url or not supabase_api_key:
            raise ValueError("Supabase credentials are missing. Please check your .env file.")
        
        openai_client = OpenAI(api_key=openai_api_key)
        supabase_client = create_client(supabase_url, supabase_api_key)
        
        logger.info("✅ Successfully initialized OpenAI and Supabase clients")
        return openai_client, supabase_client
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize clients: {e}")
        raise

def get_query_embedding(openai_client: OpenAI, query: str) -> List[float]:
    """Generate embedding for user query with error handling."""
    try:
        response = openai_client.embeddings.create(
            input=query.strip(),
            model=EMBEDDING_MODEL,
            dimensions=512
        )
        embedding = response.data[0].embedding
        logger.info(f"✅ Generated embedding for query: '{query[:50]}...'")
        return embedding
    except Exception as e:
        logger.error(f"❌ Failed to generate embedding: {e}")
        raise

def search_movies(
    supabase_client: Client, 
    query_embedding: List[float], 
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    match_count: int = DEFAULT_MATCH_COUNT
) -> List[Dict[str, Any]]:
    """Search for similar movies using vector similarity."""
    try:
        result = supabase_client.rpc("match_movies_jelly", {
            "query_embedding": query_embedding,
            "match_threshold": match_threshold,
            "match_count": match_count
        }).execute()
        
        if result.data:
            logger.info(f"✅ Found {len(result.data)} matching movies")
            return result.data
        else:
            logger.info("ℹ️ No matching movies found")
            return []
            
    except Exception as e:
        logger.error(f"❌ Error searching movies: {e}")
        raise

def generate_movie_response(
    openai_client: OpenAI, 
    movie_contexts: List[str], 
    user_query: str,
    temperature: float = DEFAULT_TEMPERATURE
) -> str:
    """Generate AI response about movies using retrieved context."""
    try:
        # Combine all movie contexts
        combined_context = "\n\n".join(movie_contexts)
        
        messages = [
            {"role": "system", "content": MOVIE_ASSISTANT_PROMPT},
            {
                "role": "user", 
                "content": f"Movie context:\n{combined_context}\n\nUser Question: {user_query}"
            }
        ]
        
        response = openai_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            temperature=temperature,
            frequency_penalty=DEFAULT_FREQUENCY_PENALTY,
            max_tokens=500  # Limit response length
        )
        
        answer = response.choices[0].message.content
        logger.info("✅ Generated AI response")
        return answer
        
    except Exception as e:
        logger.error(f"❌ Error generating response: {e}")
        raise

def format_movie_results(matches: List[Dict[str, Any]]) -> None:
    """Display movie search results in a user-friendly format."""
    print("\n" + "="*60)
    print("🎬 MOVIE SEARCH RESULTS")
    print("="*60)
    
    for idx, match in enumerate(matches, 1):
        similarity = match.get('similarity', 0)
        content = match.get('content', 'No content available')
        
        print(f"\n🔹 Result {idx} (Relevance: {similarity:.1%})")
        print("-" * 40)
        print(content[:200] + "..." if len(content) > 200 else content)

def movie_search_assistant(
    query: str,
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    match_count: int = DEFAULT_MATCH_COUNT,
    show_sources: bool = False
) -> None:
    """Main function to search and respond about movies."""
    try:
        if not query.strip():
            print("❌ Please provide a valid movie question.")
            return
            
        print(f"\n🔍 Searching for: '{query}'")
        print("-" * 50)
        
        # Initialize clients
        openai_client, supabase_client = initialize_clients()
        
        # Get embedding for user query
        query_embedding = get_query_embedding(openai_client, query)
        
        # Search for similar movies
        matches = search_movies(
            supabase_client, 
            query_embedding, 
            match_threshold, 
            match_count
        )
        
        if not matches:
            print("❌ No movies found matching your query.")
            print("💡 Try rephrasing your question or using different keywords.")
            return
        
        # Extract movie contexts
        movie_contexts = [match['content'] for match in matches]
        
        # Generate AI response
        ai_response = generate_movie_response(openai_client, movie_contexts, query)
        
        # Display results
        print("\n🤖 AI ASSISTANT RESPONSE:")
        print("="*50)
        print(ai_response)
        
        # Optionally show source matches
        if show_sources:
            format_movie_results(matches)
            
    except Exception as e:
        logger.error(f"❌ Movie search failed: {e}")
        print(f"❌ Sorry, something went wrong: {e}")

def main():
    """Main execution function with example queries."""
    # Example queries - you can modify these or make it interactive
    queries = [
        # "What's the movie Hridayam about?",
        # "comedy movies",
        # "action movies in animation",
        # "movies directed by Christopher Nolan",
        # "who is the acted in the movie Hridayam?"
        "best rated movies in 2025"
    ]
    
    for query in queries:
        movie_search_assistant(
            query=query,
            match_threshold=0.0,  # Lower threshold for more results
            match_count=5,        # Get top 2 matches
            show_sources=False    # Set to True to see source matches
        )
        print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    main()