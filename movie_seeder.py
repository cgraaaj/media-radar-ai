import redis
import json
import re
import os
from dotenv import load_dotenv
import psycopg2
from openai import OpenAI



# Load environment variables
load_dotenv()
EMBEDDING_MODEL = "text-embedding-3-small"  
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def format_movie(data):
    title = data.get('title', 'Unknown Title')
    year = data.get('releaseYear', 'Unknown Year')
    mpaa = data.get('mpaaRating', 'NA')
    # Genres - convert to list
    genres_data = data.get('genres', 'NA')
    if isinstance(genres_data, str):
        if genres_data == 'NA':
            genres = ['Unknown']
        else:
            # Split by common separators
            genres = [g.strip() for g in re.split(r'[,&]|and', genres_data) if g.strip()]
    elif isinstance(genres_data, list):
        genres = genres_data
    else:
        genres = ['Unknown']
    
    # Extract rating
    rating = data.get('content', '').split('Rated ')[-1].split()[0] if 'Rated' in data.get('content', '') else 0
    
    # Extract duration in minutes
    match = re.search(r'\((\d+)\s*min\)', data.get('content', ''))
    if match:
        duration_min = int(match.group(1))  # Keep as integer for database
    else:
        duration_min = 120  # Default duration in minutes
    
    # Summary up to "Directed by"
    content = data.get('content', '')
    summary = content.split('. Directed by')[0] + '.' if 'Directed by' in content else content

    # Director(s) - convert to list
    if 'Directed by' in content:
        directors_text = content.split('Directed by ')[-1].split('.')[0]
        # Split by common separators and clean up
        directors = [d.strip() for d in re.split(r'[,&]|and', directors_text) if d.strip()]
    else:
        directors = ['Unknown Director']

    # Stars/Cast - convert to list
    if 'Starring' in content:
        stars_text = content.split('Starring')[-1].split('.')[0].strip()
        # Split by common separators and clean up
        stars = [s.strip() for s in re.split(r'[,&]|and', stars_text) if s.strip()]
    else:
        stars = ['Unknown Cast']
    
    # Languages
    lang = data.get('languages', {})
    audio = lang.get('audio', 'unknown')
    subs = lang.get('subtitles', 'unknown')
    video = lang.get('video', 'unknown')

    return {
        "title": title,
        "year": year,
        "mc": mpaa,
        "duration_min": duration_min,  # Use duration_min instead of duration
        "rating": rating,
        "genres": genres,
        "directors": directors,
        "cast": stars,
        "summary": summary
    }
# Audio: {audio.upper()} | Subtitles: {subs.upper()} | Video Language: {video.upper()}

# Redis configuration
REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')
REDIS_PORT = int(os.getenv('REDIS_PORT', 6379))
REDIS_DB = int(os.getenv('REDIS_DB', 0))
REDIS_USERNAME = os.getenv('REDIS_USERNAME', None)
REDIS_PASSWORD = os.getenv('REDIS_PASSWORD', None)

# Connect to Redis with error handling
try:
    r = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        username=REDIS_USERNAME,
        password=REDIS_PASSWORD,
        decode_responses=True
    )
except redis.ConnectionError as e:
    print(f"Failed to connect to Redis: {e}")
    r = None  # Set to None so the application can handle the failure gracefully
    raise e


# --- Helper to build a text doc for embedding ---
def build_doc(m):
    def ensure_list(x):
        if isinstance(x, str):
            return [x]
        return x

    genres = ", ".join(ensure_list(m["genres"]))
    directors = ", ".join(ensure_list(m["directors"]))
    cast = ", ".join(ensure_list(m["cast"]))

    parts = [
        f"{m['title']} ({m['year']}, {m['mc']}) — {m['duration_min']} min — rating {m['rating']}.",
        f"Genres: {genres}.",
        f"Directed by {directors}.",
        f"Cast: {cast}.",
        f"Summary: {m['summary']}"
    ]
    return " ".join(parts)


# --- DB connection ---
conn = psycopg2.connect(
    host="192.168.1.72",
    port=5430,
    dbname="media-radar",
    user="mr_admin",
    password="mr@postgress",
)
cur = conn.cursor()



raw_data = r.get('jellyfin_meta_last_modified')
if raw_data:
    try:
        movies = json.loads(raw_data)  # No need to decode since decode_responses=True
        moviedata = [format_movie(movie) for movie in movies['data']]
        for m in moviedata:
            doc = build_doc(m)
            emb = client.embeddings.create(
                model="text-embedding-3-small",
                input=doc,
                dimensions=512
            ).data[0].embedding  # 1536-dim vector

            # Format arrays for PostgreSQL (PostgreSQL will quote elements with spaces automatically)
            genres_array = '{' + ','.join(m["genres"]) + '}'
            directors_array = '{' + ','.join(m["directors"]) + '}'
            cast_array = '{' + ','.join(m["cast"]) + '}'
            
            cur.execute(
                """
                INSERT INTO movies_app.movies
                (title, movie_year, region, duration_min, rating, genres, directors, cast_members, summary, embedding, tsv)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, to_tsvector(%s))
                """,
                (
                    m["title"],
                    m["year"],
                    m["mc"],
                    m["duration_min"],  # Use duration_min instead of duration
                    m["rating"],
                    genres_array,
                    directors_array,
                    cast_array,
                    m["summary"],
                    emb,
                    build_doc(m),
                )
            )
        
        conn.commit()
        print(f"Successfully inserted {len(moviedata)} movies")
        
    except Exception as e:
        print(f"{e}")
