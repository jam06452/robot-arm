"""Summarize a recorded session (default: the newest in recordings/).
Usage: PYTHONPATH=. python3 tools/analyze_session.py [recording.jsonl]"""
import sys
from pathlib import Path
from session_log import load
from session_replay import summarize

path = Path(sys.argv[1]) if len(sys.argv) > 1 else max(
    (Path(__file__).resolve().parents[1] / 'recordings').glob('*.jsonl'), key=lambda p: p.stat().st_mtime)
print(path)
print(summarize(load(path)))
