"""Read-only code repository tools.

The agent reads code; it never runs, imports, writes or deletes anything.
Every hit carries the file's SHA-256 and line numbers so it can become an
evidence record with a verbatim quote.
"""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import io
import json
import re
import tokenize
import zipfile

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: pyproject.toml manifests are skipped
    tomllib = None
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

MAX_FILE_BYTES = 1_000_000
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".mypy_cache", ".pytest_cache"}
TEXT_SUFFIXES = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rb", ".java", ".kt", ".rs", ".php", ".cs", ".swift",
    ".md", ".txt", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".json", ".env.example", ".sql", ".html", ".sh",
}
DOC_SUFFIXES = {".md", ".txt", ".rst"}
TEXT_NAMES = {"Dockerfile", "Makefile", "requirements.txt", "Pipfile", "Gemfile", "go.mod"}


class RepoError(ValueError):
    pass


@dataclass
class Hit:
    path: str  # repo-relative, forward slashes
    line: int
    text: str
    sha256: str


@dataclass
class FunctionInfo:
    path: str
    name: str
    qualname: str
    kind: str  # function, async function, class, method
    start_line: int
    end_line: int
    signature: str
    docstring: str
    sha256: str


@dataclass
class Dependency:
    name: str
    spec: str
    manifest: str
    line: int
    sha256: str


@dataclass
class Repo:
    """A repository folder opened read-only. Paths outside it are refused."""

    root: Path
    _cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def open(cls, path: str | Path) -> "Repo":
        root = Path(path).resolve()
        if not root.is_dir():
            raise RepoError(f"{path} is not a folder")
        return cls(root)

    @classmethod
    def from_zip(cls, zip_path: str | Path, dest: str | Path) -> "Repo":
        """Extract a zip into dest (refusing entries that escape it) and open it."""
        dest = Path(dest).resolve()
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                target = (dest / info.filename).resolve()
                if not target.is_relative_to(dest):
                    raise RepoError(f"zip entry escapes the folder: {info.filename}")
                if info.file_size > MAX_FILE_BYTES * 20:
                    continue
                zf.extract(info, dest)
        # If the zip holds a single top-level folder, use it as the root.
        children = [p for p in dest.iterdir() if not p.name.startswith("__MACOSX")]
        root = children[0] if len(children) == 1 and children[0].is_dir() else dest
        return cls.open(root)

    # ----------------------------------------------------------------- files

    def _resolve(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if not p.is_relative_to(self.root):
            raise RepoError(f"path escapes the repository: {rel}")
        return p

    def rel(self, p: Path) -> str:
        return PurePosixPath(p.relative_to(self.root)).as_posix()

    def files(self, globs: list[str] | None = None) -> list[str]:
        """Repo-relative text files, sorted, optionally filtered by glob patterns."""
        out = []
        for p in sorted(self.root.rglob("*")):
            if not p.is_file() or any(part in SKIP_DIRS for part in p.relative_to(self.root).parts):
                continue
            if p.suffix.lower() not in TEXT_SUFFIXES and p.name not in TEXT_NAMES:
                continue
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
            rel = self.rel(p)
            if globs and not any(fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(p.name, g) for g in globs):
                continue
            out.append(rel)
        return out

    def _load(self, rel: str) -> tuple[list[str], str]:
        if rel not in self._cache:
            data = self._resolve(rel).read_bytes()
            text = data.decode("utf-8", errors="replace")
            self._cache[rel] = (text.splitlines(), hashlib.sha256(data).hexdigest())
        return self._cache[rel]

    def sha256(self, rel: str) -> str:
        return self._load(rel)[1]

    def read_lines(self, rel: str, start: int = 1, end: int | None = None) -> list[str]:
        """Lines start..end (1-based, inclusive) of a file."""
        lines, _ = self._load(rel)
        end = len(lines) if end is None else min(end, len(lines))
        if start < 1 or start > max(end, 1):
            raise RepoError(f"bad line range {start}..{end} for {rel} ({len(lines)} lines)")
        return lines[start - 1 : end]

    def line_kind(self, rel: str, line: int) -> str:
        """'code', 'comment' (comment or docstring) or 'docs' (markdown/text files, config is code)."""
        p = PurePosixPath(rel)
        if p.suffix.lower() in DOC_SUFFIXES and not p.name.startswith("requirements"):
            return "docs"
        return "comment" if line in self._comment_lines(rel) else "code"

    def _comment_lines(self, rel: str) -> set[int]:
        key = ("comments", rel)
        if key in self._cache:
            return self._cache[key]
        lines, _ = self._load(rel)
        out: set[int] = set()
        if rel.endswith(".py"):
            src = "\n".join(lines)
            try:
                for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                    if tok.type == tokenize.COMMENT and not lines[tok.start[0] - 1][: tok.start[1]].strip():
                        out.add(tok.start[0])  # whole-line comment
                tree = ast.parse(src)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                        first = node.body[0]
                        if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) and isinstance(first.value.value, str):
                            out.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
            except (SyntaxError, tokenize.TokenError):
                pass
        else:
            in_block = False
            for i, line in enumerate(lines, 1):
                s = line.strip()
                if in_block or s.startswith(("//", "#", "/*", "*", "<!--", "--")):
                    out.add(i)
                if "/*" in s or "<!--" in s:
                    in_block = True
                if "*/" in s or "-->" in s:
                    in_block = False
        self._cache[key] = out
        return out

    # ----------------------------------------------------------------- search

    def search(
        self,
        pattern: str,
        globs: list[str] | None = None,
        ignore_case: bool = True,
        max_hits: int = 200,
    ) -> list[Hit]:
        """Regex search over text files. Returns matching lines with file hashes."""
        try:
            rx = re.compile(pattern, re.I if ignore_case else 0)
        except re.error as e:
            raise RepoError(f"bad pattern {pattern!r}: {e}") from None
        hits: list[Hit] = []
        for rel in self.files(globs):
            lines, digest = self._load(rel)
            for i, line in enumerate(lines, 1):
                if rx.search(line):
                    hits.append(Hit(rel, i, line.rstrip(), digest))
                    if len(hits) >= max_hits:
                        return hits
        return hits

    def functions(self, name_pattern: str = ".*", globs: list[str] | None = None) -> list[FunctionInfo]:
        """Python functions, methods and classes whose name matches name_pattern (AST, never imported)."""
        rx = re.compile(name_pattern, re.I)
        out: list[FunctionInfo] = []
        for rel in self.files(globs or ["*.py"]):
            if not rel.endswith(".py"):
                continue
            lines, digest = self._load(rel)
            try:
                tree = ast.parse("\n".join(lines), filename=rel)
            except SyntaxError:
                continue
            out.extend(_walk_defs(tree, rel, digest, rx, prefix=""))
        return out

    # ----------------------------------------------------------------- dependencies

    def dependencies(self) -> list[Dependency]:
        """Declared dependencies from requirements*.txt, pyproject.toml and package.json."""
        deps: list[Dependency] = []
        for rel in self.files():
            name = PurePosixPath(rel).name
            if fnmatch.fnmatch(name, "requirements*.txt"):
                deps.extend(self._requirements(rel))
            elif name == "pyproject.toml":
                deps.extend(self._pyproject(rel))
            elif name == "package.json":
                deps.extend(self._package_json(rel))
        return deps

    def _requirements(self, rel: str) -> list[Dependency]:
        lines, digest = self._load(rel)
        out = []
        for i, raw in enumerate(lines, 1):
            line = raw.split("#", 1)[0].strip()
            if not line or line.startswith("-"):
                continue
            m = re.match(r"([A-Za-z0-9_.\-]+)(\[[^\]]*\])?\s*(.*)", line)
            if m:
                out.append(Dependency(m.group(1).lower(), (m.group(2) or "") + m.group(3), rel, i, digest))
        return out

    def _pyproject(self, rel: str) -> list[Dependency]:
        lines, digest = self._load(rel)
        if tomllib is None:
            return []
        try:
            data = tomllib.loads("\n".join(lines))
        except tomllib.TOMLDecodeError:
            return []
        specs = list(data.get("project", {}).get("dependencies", []))
        for group in data.get("project", {}).get("optional-dependencies", {}).values():
            specs.extend(group)
        specs.extend(f"{k} {v if isinstance(v, str) else ''}" for k, v in data.get("tool", {}).get("poetry", {}).get("dependencies", {}).items())
        out = []
        for spec in specs:
            m = re.match(r"\s*([A-Za-z0-9_.\-]+)(.*)", spec)
            if m:
                out.append(Dependency(m.group(1).lower(), m.group(2).strip(), rel, _find_line(lines, m.group(1)), digest))
        return out

    def _package_json(self, rel: str) -> list[Dependency]:
        lines, digest = self._load(rel)
        try:
            data = json.loads("\n".join(lines))
        except json.JSONDecodeError:
            return []
        out = []
        for section in ("dependencies", "devDependencies"):
            for name, spec in (data.get(section) or {}).items():
                out.append(Dependency(name.lower(), str(spec), rel, _find_line(lines, f'"{name}"'), digest))
        return out


def _find_line(lines: list[str], needle: str) -> int:
    for i, line in enumerate(lines, 1):
        if needle in line:
            return i
    return 1


def _walk_defs(node, rel, digest, rx, prefix) -> list[FunctionInfo]:
    out = []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            qual = f"{prefix}{child.name}"
            if isinstance(child, ast.ClassDef):
                kind = "class"
                sig = f"class {child.name}"
            else:
                kind = "method" if prefix else ("async function" if isinstance(child, ast.AsyncFunctionDef) else "function")
                sig = f"{'async ' if isinstance(child, ast.AsyncFunctionDef) else ''}def {child.name}({ast.unparse(child.args)})"
            if rx.search(child.name):
                out.append(
                    FunctionInfo(
                        rel, child.name, qual, kind, child.lineno, child.end_lineno or child.lineno, sig,
                        (ast.get_docstring(child) or "").split("\n")[0], digest,
                    )
                )
            out.extend(_walk_defs(child, rel, digest, rx, prefix=f"{qual}."))
    return out


def as_dicts(items) -> list[dict]:
    return [asdict(i) for i in items]
