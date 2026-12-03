"""Where drive data lives: data/rlogs/SEGMENT/ holds each segment's logs, data/videos/SEGMENT/ its camera files."""
from pathlib import Path

DATA = Path(__file__).resolve().parent/'data'
RLOGS = DATA/'rlogs'
VIDEOS = DATA/'videos'
