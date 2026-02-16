from fastapi.testclient import TestClient

from pathfinder.agent import detect_intent, extract_role, resolve_question, run_agent
from pathfinder.app import app
from pathfinder.ingest import split_text
from pathfinder.store import LocalVectorStore, cosine, embed_text
from pathfinder.tools import salary_lookup, search_jobs

client = TestClient(app)


def test_detect_intent_and_role():
    assert detect_intent("What is the salary for a data engineer?") == "salary"
    assert detect_intent("Find software engineer jobs in Ontario") == "jobs"
    assert detect_intent("What career resources are at McMaster?") == "program"
    assert extract_role("I want to be a machine learning engineer") == "machine learning engineer"


def test_multi_turn_role_resolution():
    history = [{"role": "user", "content": "What is the salary for a data engineer?"}]
    assert "data engineer" in resolve_question("What about jobs?", history)


def test_split_text_respects_size():
    text = "First sentence here. Second sentence follows. " * 40
    chunks = split_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)


def test_vector_search_returns_ranked_citations(tmp_path):
    store = LocalVectorStore(str(tmp_path / "index.json"))
    store.add_texts(
        ["Resume critiques are offered by the Student Success Centre."], source="career.txt"
    )
    store.add_texts(["The campus library opens at eight in the morning."], source="library.txt")
    store.save()
    reloaded = LocalVectorStore(str(tmp_path / "index.json"))
    reloaded.load()
    hits = reloaded.search("Where can I get resume critiques?", top_k=2)
    assert hits[0]["chunk_id"] == "career-0"
    assert 0.0 <= hits[0]["score"] <= 1.0
    assert cosine(embed_text("salary"), embed_text("pay")) > 0.0


def test_tools_return_grounded_records():
    salary = salary_lookup("data engineer", "Canada")
    assert salary["found"] is True
    assert salary["median_salary_cad"] > 0
    jobs = search_jobs("software engineer", "Ontario")
    assert jobs["count"] >= 2
    assert all(
        "Toronto" in job["location"] or "Hamilton" in job["location"] for job in jobs["jobs"]
    )


def test_agent_salary_and_jobs(tmp_path, monkeypatch):
    store = LocalVectorStore(str(tmp_path / "index.json"))
    store.add_texts(
        ["McMaster offers career coaching and resume critiques."], source="McMaster Data.pdf"
    )
    store.save()
    monkeypatch.setattr("pathfinder.config.settings.store_path", str(tmp_path / "index.json"))

    salary = run_agent("What is the salary range for a data engineer in Canada?")
    assert salary["intent"] == "salary"
    assert "$112,000" in salary["answer"]
    assert "McMaster Data.pdf" in salary["citations"]

    jobs = run_agent("Find software engineer jobs in Ontario.")
    assert jobs["intent"] == "jobs"
    assert "Northstar Systems" in jobs["answer"]


def test_api_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr("pathfinder.config.settings.store_path", str(tmp_path / "index.json"))
    assert client.get("/api/health").json() == {"ok": True, "chunks": 0}
    assert client.get("/").status_code == 200

    monkeypatch.setattr("pathfinder.config.settings.data_dir", "data-sources")
    ingested = client.post("/api/ingest").json()
    assert ingested["files"] >= 1
    assert ingested["chunks"] > 0

    chat = client.post(
        "/api/chat", json={"question": "What is the median salary for a software engineer?"}
    ).json()
    assert chat["intent"] == "salary"
    assert "CAD" in chat["answer"]
    assert chat["citations"]

    live = client.get("/api/jobs/live", params={"role": "software engineer"}).json()
    assert live["ok"] is False
    assert live["jobs"] == []
