"""Where drive data lives: data/rlogs/SEGMENT/ holds each segment's logs, data/videos/SEGMENT/ its camera files."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = next((d for d in (HERE/'data', HERE.parent/'data') if d.is_dir()), HERE/'data')  # one folder up as a submodule of op-data
RLOGS = DATA/'rlogs'
VIDEOS = DATA/'videos'
