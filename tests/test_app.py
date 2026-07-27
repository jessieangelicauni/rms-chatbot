import json

import app


def test_save_to_dataset_creates_file_when_missing(tmp_path, monkeypatch):
    dataset_path = tmp_path / "eval_dataset.json"
    monkeypatch.setattr(app, "DATASET_PATH", dataset_path)

    app._save_to_dataset("how do I do X?", "Here's how...", ["manual.docx"])

    saved = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert saved == [{
        "question": "how do I do X?",
        "expected_answer": "Here's how...",
        "expected_sources": ["manual.docx"],
    }]


def test_save_to_dataset_handles_empty_existing_file(tmp_path, monkeypatch):
    dataset_path = tmp_path / "eval_dataset.json"
    dataset_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(app, "DATASET_PATH", dataset_path)

    app._save_to_dataset("how do I do X?", "Here's how...", ["manual.docx"])

    saved = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert saved == [{
        "question": "how do I do X?",
        "expected_answer": "Here's how...",
        "expected_sources": ["manual.docx"],
    }]


def test_save_to_dataset_updates_existing_question(tmp_path, monkeypatch):
    dataset_path = tmp_path / "eval_dataset.json"
    dataset_path.write_text(
        json.dumps([{
            "question": "how do I do X?",
            "expected_answer": "old answer",
            "expected_sources": ["old.docx"],
        }]),
        encoding="utf-8",
    )
    monkeypatch.setattr(app, "DATASET_PATH", dataset_path)

    app._save_to_dataset("how do I do X?", "new answer", ["new.docx"])

    saved = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert saved == [{
        "question": "how do I do X?",
        "expected_answer": "new answer",
        "expected_sources": ["new.docx"],
    }]
