"""Download safety guards enforcing file-extension whitelists and byte caps."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlparse

import httpx

DEFAULT_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB per source

ALLOWED_DOWNLOAD_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".md",
        ".txt",
        ".csv",
        ".tsv",
        ".parquet",
    }
)

DISALLOWED_DOWNLOAD_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".tar",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".zip",
        ".7z",
        ".rar",
        ".bin",
        ".iso",
        ".img",
        ".dmg",
        ".exe",
        ".whl",
        ".so",
        ".dylib",
        ".pkl",
        ".pt",
        ".safetensors",
        ".onnx",
        ".h5",
        ".mp4",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".pdf",
        ".xlsx",
    }
)

_DISALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "application/x-tar",
        "application/gzip",
        "application/x-gzip",
        "application/zip",
        "application/x-bzip2",
        "application/x-xz",
        "application/octet-stream",
        "application/pdf",
    }
)

_DISALLOWED_CONTENT_PREFIXES: tuple[str, ...] = ("image/", "video/", "audio/")
_HTML_CONTENT_TYPES: frozenset[str] = frozenset({"text/html", "application/xhtml+xml"})

_CORPUS_FILENAME_RE = re.compile(r"(^|[._-])corpus([._-]|$)")


def _validate_url_safety(url: str) -> tuple[str, str]:
    """Check scheme/netloc and reject disallowed archives, containers, sandbox dirs, and corpora."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise DownloadGuardError(f"Invalid HTTP(S) URL: {url!r}")

    url_path = parsed.path.lower()
    basename = Path(url_path.rstrip("/")).name if url_path.strip("/") else ""

    if any(url_path.endswith(ext) for ext in DISALLOWED_DOWNLOAD_EXTENSIONS):
        raise DownloadGuardError(f"Disallowed archive/binary URL rejected: {url}")

    if basename == "dockerfile" or basename.startswith("dockerfile.") or "docker-compose" in basename:
        raise DownloadGuardError(f"Container definition file rejected: {url}")

    if "/environment/" in url_path or "/solution/" in url_path or "/tests/" in url_path:
        raise DownloadGuardError(f"Sandbox/environment asset path rejected: {url}")

    if "trajectory" in basename:
        raise DownloadGuardError(f"Trajectory dump rejected: {url}")

    if _CORPUS_FILENAME_RE.search(basename):
        raise DownloadGuardError(f"Retrieval corpus dump rejected: {url}")

    return url_path, basename


class DownloadGuardError(ValueError):
    """Raised when a download violates extension, asset-type, or max-bytes limits."""


class DownloadGuard:
    """Enforces allowed extensions, asset exclusions, and total byte budgets."""

    def __init__(
        self,
        out_dir: Path,
        max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
        *,
        client: httpx.Client | None = None,
        timeout_sec: float = 30.0,
        max_retries: int = 6,
    ) -> None:
        if max_bytes <= 0:
            raise DownloadGuardError(f"max_bytes must be positive, got {max_bytes}")
        self.out_dir = Path(out_dir)
        self.max_bytes = max_bytes
        self.used_bytes = 0
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self._owns_client = client is None
        self._client = client or httpx.Client(
            follow_redirects=True,
            timeout=timeout_sec,
            headers={"User-Agent": "dsh-smartsaver-ingest/0.1"},
        )

    @property
    def remaining_bytes(self) -> int:
        with self._lock:
            return max(0, self.max_bytes - self.used_bytes)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> DownloadGuard:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _resolve_dest_path(self, dest_relpath: Path) -> Path:
        if dest_relpath.is_absolute():
            raise DownloadGuardError(f"Destination path must be relative: {dest_relpath}")
        base = self.out_dir.resolve()
        target = (base / dest_relpath).resolve()
        if not target.is_relative_to(base):
            raise DownloadGuardError(f"Path traversal rejected: {dest_relpath}")
        ext = target.suffix.lower()
        if ext not in ALLOWED_DOWNLOAD_EXTENSIONS:
            raise DownloadGuardError(
                f"Disallowed destination file extension {ext!r} for {dest_relpath}; "
                f"allowed={sorted(ALLOWED_DOWNLOAD_EXTENSIONS)}"
            )
        return target

    def validate_target(
        self,
        url: str,
        dest_relpath: Path,
        *,
        allow_api_endpoint: bool = False,
        allow_html_metadata: bool = False,
    ) -> Path:
        """Validate both remote URL target and local destination path before requesting."""
        dest_path = self._resolve_dest_path(dest_relpath)
        _url_path, basename = _validate_url_safety(url)

        if not allow_api_endpoint and not allow_html_metadata:
            url_ext = Path(basename).suffix.lower()
            if url_ext not in ALLOWED_DOWNLOAD_EXTENSIONS:
                raise DownloadGuardError(
                    f"Disallowed remote extension {url_ext!r} for URL {url}; "
                    f"allowed={sorted(ALLOWED_DOWNLOAD_EXTENSIONS)}"
                )

        return dest_path

    def fetch_bytes(
        self,
        url: str,
        *,
        dest_relpath: Path,
        method: str = "GET",
        json_body: object | None = None,
        headers: Mapping[str, str] | None = None,
        allow_api_endpoint: bool = False,
        allow_html_metadata: bool = False,
    ) -> bytes:
        """Stream response bytes while strictly enforcing max-bytes budget."""
        self.validate_target(
            url,
            dest_relpath,
            allow_api_endpoint=allow_api_endpoint,
            allow_html_metadata=allow_html_metadata,
        )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._stream_once(
                    url=url,
                    method=method,
                    json_body=json_body,
                    headers=headers,
                    allow_html_metadata=allow_html_metadata,
                )
            except DownloadGuardError:
                raise
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in {
                    429,
                    500,
                    502,
                    503,
                    504,
                }:
                    raise
                last_exc = exc
                if attempt < self.max_retries:
                    delay = min(30.0, 0.5 * (2**attempt))
                    if isinstance(exc, httpx.HTTPStatusError):
                        retry_after = exc.response.headers.get("retry-after")
                        if retry_after is not None:
                            try:
                                delay = max(delay, min(60.0, float(retry_after)))
                            except ValueError:
                                pass
                        elif exc.response.status_code == 429:
                            delay = max(delay, 5.0 * (attempt + 1))
                    time.sleep(delay)

        assert last_exc is not None
        raise last_exc

    def _stream_once(
        self,
        *,
        url: str,
        method: str,
        json_body: object | None,
        headers: Mapping[str, str] | None,
        allow_html_metadata: bool = False,
    ) -> bytes:
        chunks: list[bytes] = []
        with self._client.stream(method, url, json=json_body, headers=headers) as resp:
            resp.raise_for_status()
            final_url = str(resp.url)
            _validate_url_safety(final_url)

            ctype = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
            if ctype in _DISALLOWED_CONTENT_TYPES or ctype.startswith(_DISALLOWED_CONTENT_PREFIXES):
                raise DownloadGuardError(
                    f"Disallowed binary/media Content-Type {ctype!r} from {final_url}"
                )
            if not allow_html_metadata and ctype in _HTML_CONTENT_TYPES:
                raise DownloadGuardError(
                    f"Unexpected HTML Content-Type {ctype!r} from {final_url} "
                    f"with allow_html_metadata=False"
                )

            raw_len = resp.headers.get("content-length")
            if raw_len is not None:
                try:
                    declared = int(raw_len)
                except ValueError:
                    declared = 0
                with self._lock:
                    rem = max(0, self.max_bytes - self.used_bytes)
                if declared > rem:
                    raise DownloadGuardError(
                        f"Content-Length {declared} exceeds remaining max-bytes budget "
                        f"({rem} of {self.max_bytes}) for {url}"
                    )

            for chunk in resp.iter_bytes():
                if not chunk:
                    continue
                with self._lock:
                    if self.used_bytes + len(chunk) > self.max_bytes:
                        raise DownloadGuardError(
                            f"Streamed payload exceeds max-bytes limit ({self.max_bytes}) while fetching {url}"
                        )
                    self.used_bytes += len(chunk)
                chunks.append(chunk)

        return b"".join(chunks)

    def download_file(
        self,
        url: str,
        dest_relpath: Path,
        *,
        method: str = "GET",
        json_body: object | None = None,
        headers: Mapping[str, str] | None = None,
        allow_api_endpoint: bool = False,
        allow_html_metadata: bool = False,
        skip_existing: bool = False,
    ) -> Path:
        """Fetch validated URL within byte budget and write atomically under out_dir."""
        dest_path = self.validate_target(
            url,
            dest_relpath,
            allow_api_endpoint=allow_api_endpoint,
            allow_html_metadata=allow_html_metadata,
        )
        if skip_existing and dest_path.is_file():
            size = dest_path.stat().st_size
            with self._lock:
                if self.used_bytes + size > self.max_bytes:
                    raise DownloadGuardError(
                        f"Cached file {dest_relpath} ({size} bytes) exceeds max-bytes limit ({self.max_bytes})"
                    )
                self.used_bytes += size
            return dest_path
        payload = self.fetch_bytes(
            url,
            dest_relpath=dest_relpath,
            method=method,
            json_body=json_body,
            headers=headers,
            allow_api_endpoint=allow_api_endpoint,
            allow_html_metadata=allow_html_metadata,
        )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
        tmp_path.write_bytes(payload)
        tmp_path.replace(dest_path)
        return dest_path

    def write_bytes(self, dest_relpath: Path, content: bytes) -> Path:
        """Write derived local JSON/metadata under out_dir after checking extension & traversal."""
        dest_path = self._resolve_dest_path(dest_relpath)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
        tmp_path.write_bytes(content)
        tmp_path.replace(dest_path)
        return dest_path
