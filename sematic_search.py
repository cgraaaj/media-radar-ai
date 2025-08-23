import psycopg2
from openai import OpenAI
import os
from dotenv import load_dotenv

# --- OpenAI client ---
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# --- Database connection ---
conn = psycopg2.connect(
    host="192.168.1.72",
    port=5430,
    dbname="media-radar",
    user="mr_admin",
    password="mr@postgress",
)
cur = conn.cursor()

def search_movies(query_text, top_k=5):
    """
    Perform semantic search on movies_app.movies using text-embedding-3-small (512 dim).
    """
    # Generate embedding for query
    emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=query_text,
        dimensions=512
    ).data[0].embedding

    # Perform vector similarity search
    cur.execute("""
        SELECT
            id,
            title,
            movie_year,
            rating,
            summary,
            1 - (embedding <=> %s::vector) AS similarity
        FROM movies_app.movies
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """, (emb, emb, top_k))

    results = cur.fetchall()

    print(f"\nTop {top_k} results for: \"{query_text}\"")
    for r in results:
        movie_id, title, year, rating, summary, sim = r
        print(f"- {title} ({year}) | rating {rating} | similarity={sim:.4f}")
        print(f"  Summary: {summary[:120]}...\n")

    return results

if __name__ == "__main__":
    # Example searches
    search_movies("college love story")
    search_movies("funny revenge comedy", top_k=3)
    search_movies("family and relationships", top_k=3)

cur.close()
conn.close()
