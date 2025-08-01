import redis
import json
import re
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def format_movie(data):
    title = data.get('title', 'Unknown Title')
    year = data.get('releaseYear', 'Unknown Year')
    mpaa = data.get('mpaaRating', 'NA')
    
    # Extract rating
    rating = data.get('content', '').split('Rated ')[-1].split()[0] if 'Rated' in data.get('content', '') else 'N/A'
    
    # Extract duration in minutes
    match = re.search(r'\((\d+)\s*min\)', data.get('content', ''))
    if match:
        minutes = int(match.group(1))
        duration = f"{minutes // 60}h {minutes % 60}m"
    else:
        duration = "Unknown duration"
    
    # Summary up to "Directed by"
    content = data.get('content', '')
    summary = content.split('. Directed by')[0] + '.' if 'Directed by' in content else content

    # Director(s)
    if 'Directed by' in content:
        directors = content.split('Directed by ')[-1].split('.')[0]
    else:
        directors = 'Unknown Director'

    # Stars
    if 'Starring' in content:
        stars = content.split('Starring')[-1].split('.')[0].strip()
    else:
        stars = 'Unknown Stars'
    
    # Languages
    lang = data.get('languages', {})
    audio = lang.get('audio', 'unknown')
    subs = lang.get('subtitles', 'unknown')
    video = lang.get('video', 'unknown')

    return f"""{title}: {year} | {mpaa} | {duration} | {rating} rating
{summary} {directors} directed {title} and it stars {stars}.

"""
# Audio: {audio.upper()} | Subtitles: {subs.upper()} | Video Language: {video.upper()}

# Redis configuration
REDIS_HOST = os.getenv('REDIS_HOST', 'localhost')
REDIS_PORT = int(os.getenv('REDIS_PORT', 6379))
REDIS_DB = int(os.getenv('REDIS_DB', 0))
REDIS_PASSWORD = os.getenv('REDIS_PASSWORD', None)

# Connect to Redis with error handling
try:
    r = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        password=REDIS_PASSWORD,
        decode_responses=True
    )
except redis.ConnectionError as e:
    print(f"Failed to connect to Redis: {e}")
    r = None  # Set to None so the application can handle the failure gracefully
    raise e


# Adjust key pattern as needed

with open('movies.txt', 'w', encoding='utf-8') as f:
	raw_data = r.get('jellyfin_meta_last_modified')
	if raw_data:
		try:
			movies = json.loads(raw_data.decode('utf-8'))
			for movie in movies:
				movie_text = format_movie(movie)
				f.write(movie_text + "\n")
		except Exception as e:
                  print(f"{e}")
