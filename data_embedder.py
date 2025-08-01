import os
import logging
from typing import List, Dict, Any
from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client, Client
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configuration
CHUNK_SIZE = 150  # Increased for better semantic meaning
CHUNK_OVERLAP = 15
BATCH_SIZE = 100  # Process embeddings in batches
SUPABASE_BATCH_SIZE = 1000  # Supabase insert batch size
EMBEDDING_MODEL = "text-embedding-3-small"  # More efficient than ada-002

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

def initialize_clients() -> tuple[OpenAI, Client]:
    """Initialize OpenAI and Supabase clients with error handling."""
    try:
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            raise ValueError("OpenAI API key is missing or invalid.")
        openai_client = OpenAI(api_key=openai_api_key)

        supabase_url = os.getenv("SUPABASE_URL")
        supabase_api_key = os.getenv("SUPABASE_API_KEY")
        if not supabase_url or not supabase_api_key:
            raise ValueError("Supabase credentials are missing.")
        supabase_client = create_client(supabase_url, supabase_api_key)
        
        return openai_client, supabase_client
    except Exception as e:
        logger.error(f"Failed to initialize clients: {e}")
        raise

def read_movie_data(filename: str = 'movies.txt') -> str:
    """Read movie data from file with proper error handling."""
    try:
        with open(filename, 'r', encoding='utf-8') as file:
            data = file.read()
        logger.info(f"Successfully read {len(data)} characters from {filename}")
        return data
    except FileNotFoundError:
        logger.error(f"File {filename} not found")
        raise
    except Exception as e:
        logger.error(f"Error reading file {filename}: {e}")
        raise

def create_chunks(movie_data: str) -> List[str]:
    """Split movie data into optimized chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, 
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = text_splitter.create_documents([movie_data])
    chunk_texts = [chunk.page_content for chunk in chunks]
    logger.info(f"Created {len(chunk_texts)} chunks")
    return chunk_texts

def get_embeddings_batch(openai_client: OpenAI, texts: List[str]) -> List[List[float]]:
    """Get embeddings for a batch of texts efficiently."""
    try:
        response = openai_client.embeddings.create(
            input=texts,
            model=EMBEDDING_MODEL,
            dimensions=512
        )
        embeddings = [item.embedding for item in response.data]
        logger.info(f"Generated embeddings for {len(texts)} texts")
        return embeddings
    except Exception as e:
        logger.error(f"Error generating embeddings: {e}")
        raise

def insert_to_supabase(supabase_client: Client, data_batch: List[Dict[str, Any]]) -> None:
    """Insert data batch to Supabase with error handling."""
    try:
        result = supabase_client.from_("movies_jelly").insert(data_batch).execute()
        logger.info(f"Successfully inserted {len(data_batch)} records")
    except Exception as e:
        logger.error(f"Error inserting to Supabase: {e}")
        raise

def process_movie_embeddings(movie_data: str) -> None:
    """Main processing function with optimized batching and error handling."""
    try:
        # Initialize clients
        openai_client, supabase_client = initialize_clients()
        
        # Create chunks
        chunk_texts = create_chunks(movie_data)
        total_chunks = len(chunk_texts)
        
        if not chunk_texts:
            logger.warning("No chunks created from movie data")
            return
        
        # Process chunks in batches
        all_data = []
        for i in range(0, total_chunks, BATCH_SIZE):
            batch_end = min(i + BATCH_SIZE, total_chunks)
            batch_texts = chunk_texts[i:batch_end]
            
            logger.info(f"Processing batch {i//BATCH_SIZE + 1}: chunks {i+1}-{batch_end} of {total_chunks}")
            
            # Get embeddings for batch
            embeddings = get_embeddings_batch(openai_client, batch_texts)
            
            # Prepare data for this batch
            batch_data = [
                {
                    "content": text,
                    "embedding": embedding
                }
                for text, embedding in zip(batch_texts, embeddings)
            ]
            
            all_data.extend(batch_data)
            
            # Insert to Supabase in smaller batches if we've accumulated enough data
            if len(all_data) >= SUPABASE_BATCH_SIZE:
                insert_to_supabase(supabase_client, all_data[:SUPABASE_BATCH_SIZE])
                all_data = all_data[SUPABASE_BATCH_SIZE:]
        
        # Insert any remaining data
        if all_data:
            insert_to_supabase(supabase_client, all_data)
        
        logger.info(f"Processing completed successfully for {total_chunks} chunks")
        
    except Exception as e:
        logger.error(f"Error in processing: {e}")
        raise

def main():
    """Main execution function."""
    try:
        movie_data = read_movie_data()
        process_movie_embeddings(movie_data)
    except Exception as e:
        logger.error(f"Application failed: {e}")
        exit(1)

if __name__ == "__main__":
    main()