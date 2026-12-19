import json
from pathlib import Path

def load_syllabus(path: str):
  syllabus_data = None
  PATH = Path(path)
  with open(path, "r", encoding="utf-8") as file:
    syllabus_data = json.load(file)
  
  return syllabus_data