import json
import pytest
from cgpt.ingestion.loader import load_syllabus


def test_load_syllabus_valid_json(tmp_path):
  sample = {"course": "CS101", "weeks": 12}
  file_path = tmp_path / "syllabus.json"
  file_path.write_text(json.dumps(sample), encoding="utf-8")

  result = load_syllabus(str(file_path))

  assert result == sample


def test_load_syllabus_missing_file(tmp_path):
  missing_path = tmp_path / "does_not_exist.json"

  with pytest.raises(FileNotFoundError):
      load_syllabus(str(missing_path))


def test_load_syllabus_invalid_json(tmp_path):
  bad_file = tmp_path / "broken.json"
  bad_file.write_text("{not valid json", encoding="utf-8")

  with pytest.raises(json.JSONDecodeError):
    load_syllabus(str(bad_file))