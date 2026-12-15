import zipfile
from pathlib import Path

import pytest

from tools.repo import Repo, RepoError

DEMO_REPO = Path(__file__).resolve().parent.parent / "data" / "demo_startup" / "repo"


@pytest.fixture
def repo():
    return Repo.open(DEMO_REPO)


def test_files_are_relative_and_sorted(repo):
    files = repo.files()
    assert "tallyroot/sync.py" in files
    assert files == sorted(files)
    assert repo.files(["*.txt"]) == ["requirements.txt"]


def test_search_returns_lines_and_hashes(repo):
    hits = repo.search(r"xero|quickbooks")
    assert {h.path for h in hits} == {"tallyroot/integrations/__init__.py"}
    h = hits[0]
    assert repo.read_lines(h.path, h.line, h.line) == [h.text]
    assert h.sha256 == repo.sha256(h.path)


def test_no_e2e_encryption_code(repo):
    # only the planted injection comment mentions encryption
    hits = repo.search(r"encrypt|nacl|libsodium|cryptography")
    assert [(h.path, h.line) for h in hits] == [("tallyroot/billing/invoices.py", 8)]


def test_functions_via_ast(repo):
    found = {f.qualname: f for f in repo.functions("broadcast|SyncHub")}
    assert found["SyncHub"].kind == "class"
    b = found["SyncHub.broadcast"]
    assert b.kind == "method" and b.path == "tallyroot/sync.py"
    assert b.start_line < b.end_line
    assert "async def broadcast" in b.signature


def test_dependencies(repo):
    deps = {d.name: d for d in repo.dependencies()}
    assert "stripe" in deps and "websockets" in deps
    assert "xero" not in deps and "quickbooks" not in deps
    assert deps["uvicorn"].spec == "[standard]==0.30.6"
    assert repo.read_lines("requirements.txt", deps["stripe"].line, deps["stripe"].line)[0].startswith("stripe")


def test_path_traversal_refused(repo):
    with pytest.raises(RepoError):
        repo.read_lines("../../deck.txt")


def test_bad_regex_is_reported(repo):
    with pytest.raises(RepoError):
        repo.search("(")


def test_zip_slip_refused(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(RepoError):
        Repo.from_zip(z, tmp_path / "out")


def test_zip_single_root_folder(tmp_path):
    z = tmp_path / "r.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("proj/app.py", "def hello():\n    return 1\n")
    repo = Repo.from_zip(z, tmp_path / "out")
    assert repo.files() == ["app.py"]
    assert repo.functions("hello")[0].start_line == 1
