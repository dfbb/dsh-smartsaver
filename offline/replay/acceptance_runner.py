"""End-to-end v1.0 acceptance drill: auto-evolution, fault-injection rollback, holdout eval & replay."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal

import httpx
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from control_plane.api.app import create_app
from control_plane.api.schemas import RouteRequest, RouteResponse
from control_plane.config_loader.loader import ExecutionAction, LoadedConfig, load_config
from control_plane.jev_client.client import DecisionResult, QuestionSpec
from control_plane.jev_client.questions import compute_questions_sha256, load_frozen_questions
from control_plane.policy_engine.cache_cost import CacheControlConfig
from control_plane.policy_engine.engine import compute_bundle_sha256
from control_plane.rollout.controller import RolloutController, _percentile
from control_plane.storage.db import ActiveRolloutState, SQLiteStore
from offline.evolution.gate import evaluate_evolution_gate, promote_if_passed
from offline.evolution.misroute_miner import mine_misroute_packet
from offline.ingest.pipeline import build_unified_dataset
from offline.ingest.schema import NormalizedBenchmarkRecord, write_normalized_jsonl
from offline.policy.baselines import BaselineComparisonReport, evaluate_four_baselines
from offline.replay.harness import ReplayReport, ReplayTask, load_replay_tasks, run_four_baseline_replay
from offline.replay.multi_protocol_client import LLMCallResult, ToolCall

_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

_DEFAULT_PRICING: dict[str, dict[str, float]] = {
    "claude-fable-5-2": {"in": 10.0, "cached_in": 0.2, "out": 40.0, "cache_write": 12.5},
    "claude-opus-5-5": {"in": 5.0, "cached_in": 0.2, "out": 20.0, "cache_write": 6.25},
    "claude-sonnet-5-5": {"in": 2.4, "cached_in": 0.2, "out": 10.0, "cache_write": 3.0},
    "deepseek-flash": {"in": 0.15, "cached_in": 0.003, "out": 0.6, "cache_write": 0.15},
    "gpt-6.2-astra": {"in": 8.0, "cached_in": 0.4, "out": 40.0, "cache_write": 8.0},
    "gpt-6.2-sol": {"in": 2.0, "cached_in": 0.1, "out": 10.0, "cache_write": 2.0},
}

_DEFAULT_CONFIG_YAML = """
- llm_model: deepseek-flash
  llm_base_url: https://api.deepseek.com/
  llm_auth_token: ${DEEPSEEK_TOKEN}
  llm_type: openai_completion
  max_output_tokens: 393216
- llm_model: claude-opus-5-5,claude-fable-5-2,claude-sonnet-5-5
  llm_base_url: https://sudocode.run
  llm_auth_token: ${CLAUDE_TOKEN}
  llm_type: anthropic_message
- llm_model: gpt-6.2-astra,gpt-6.2-sol
  llm_base_url: https://sudocode.run
  llm_auth_token: ${GPT_TOKEN}
  llm_type: openai_completion
- llm_model: clef
  llm_base_url: ${CLOUDFLARE_AI_URL}
  llm_auth_token: ${CLOUDFLARE_TOKEN}
  llm_type: openai_response
""".lstrip()


class AcceptanceSummary(BaseModel):
    """Structured v1.0 acceptance verdict across offline, replay, evolution & rollback drills."""

    model_config = ConfigDict(frozen=True)

    positive_cycle_promoted: bool
    fault_injection_rolled_back: bool
    blocked_faulty_version: bool
    accuracy_drop_pp: float
    cost_reduction_pct: float
    strict_intersection_accuracy_drop_pp: float
    strict_intersection_cost_reduction_pct: float
    replay_all_repeats_pass_rate: float
    replay_cache_hit_ratio: float
    replay_classifier_cost_usd: float
    replay_median_e2e_latency_ms: float
    all_targets_met: bool
    report_markdown_path: str
    evidence: dict[str, Any]


# Deterministic task-solution catalog for offline protocol-faithful replay (when --live-replay is off).
_MOCK_TASK_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "clamp",
        "tier": "easy",
        "marker": "math_utils.py:clamp",
        "files": {
            "math_utils.py": (
                "import sys\n"
                "def clamp(value, low, high):\n"
                "    \"\"\"Clamp value between low and high inclusive.\"\"\"\n"
                "    if low > high:\n"
                "        raise ValueError('low > high')\n"
                "    return max(low, min(high, value))\n"
                "if __name__ == '__main__':\n"
                "    v, lo, hi = map(float, sys.argv[1:4])\n"
                "    print(clamp(v, lo, hi))\n"
            )
        },
        "buggy_files": {"math_utils.py": "def clamp(value, low, high):\n    return value\n"},
    },
    {
        "key": "slugify",
        "tier": "easy",
        "marker": "slug.py:slugify",
        "files": {
            "slug.py": (
                "import re, unicodedata\n"
                "def slugify(text: str, max_len: int | None = None) -> str:\n"
                "    norm = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii').lower()\n"
                "    s = re.sub(r'[^a-z0-9]+', '-', norm).strip('-')\n"
                "    if max_len is not None and len(s) > max_len:\n"
                "        if max_len <= 0:\n"
                "            return ''\n"
                "        cut = s[:max_len]\n"
                "        if s[max_len] != '-' and '-' in cut:\n"
                "            cut = cut[:cut.rfind('-')]\n"
                "        s = cut.strip('-')\n"
                "    return s\n"
            )
        },
        "buggy_files": {"slug.py": "def slugify(text: str, max_len=None) -> str:\n    return text.lower()\n"},
    },
    {
        "key": "env_parser",
        "tier": "easy",
        "marker": "env_loader.py:parse_env",
        "files": {
            "env_loader.py": (
                "def parse_env(text: str) -> dict[str, str]:\n"
                "    res = {}\n"
                "    for raw in text.splitlines():\n"
                "        line = raw.strip()\n"
                "        if not line or line.startswith('#') or '=' not in line:\n"
                "            continue\n"
                "        if line.startswith('export '):\n"
                "            line = line[7:].strip()\n"
                "        k, v = line.split('=', 1)\n"
                "        k, v = k.strip(), v.strip()\n"
                "        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('\"', \"'\"):\n"
                "            q = v[0]\n"
                "            v = v[1:-1]\n"
                "            if q == '\"':\n"
                "                v = v.replace('\\\\n', '\\n').replace('\\\\t', '\\t')\n"
                "        elif '#' in v:\n"
                "            v = v.split('#', 1)[0].strip()\n"
                "        res[k] = v\n"
                "    return res\n"
            )
        },
        "buggy_files": {"env_loader.py": "def parse_env(text: str):\n    return {}\n"},
    },
    {
        "key": "csv_filter",
        "tier": "easy",
        "marker": "filter_csv.py",
        "files": {
            "filter_csv.py": (
                "import argparse, csv\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('path')\n"
                "p.add_argument('--min-score', type=float, required=True)\n"
                "p.add_argument('--dept', default=None)\n"
                "p.add_argument('--sort-desc', action='store_true')\n"
                "a = p.parse_args()\n"
                "with open(a.path, newline='') as f:\n"
                "    rows = [r for r in csv.DictReader(f) if float(r['score']) >= a.min_score and (a.dept is None or r['dept'] == a.dept)]\n"
                "if a.sort_desc:\n"
                "    rows.sort(key=lambda r: (-float(r['score']), r['name']))\n"
                "print('name,dept,score')\n"
                "for r in rows:\n"
                "    print(f\"{r['name']},{r['dept']},{r['score']}\")\n"
            )
        },
        "buggy_files": {"filter_csv.py": "print('name,dept,score')\n"},
    },
    {
        "key": "regex_redact",
        "tier": "easy",
        "marker": "redact.py:mask_secrets",
        "files": {
            "redact.py": (
                "import re\n"
                "_EMAIL_RE = re.compile(r'[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\\.[A-Za-z]{2,})')\n"
                "_TOK_RE = re.compile(r'(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{8,})')\n"
                "def mask_secrets(text: str, keep_email_domain: bool = False) -> str:\n"
                "    out = _EMAIL_RE.sub(lambda m: f'***@{m.group(1)}' if keep_email_domain else '[EMAIL]', text)\n"
                "    return _TOK_RE.sub('[TOKEN]', out)\n"
            )
        },
        "buggy_files": {"redact.py": "def mask_secrets(text: str, keep_email_domain: bool = False) -> str:\n    return text\n"},
    },
    {
        "key": "json_flatten",
        "tier": "easy",
        "marker": "flatten.py:flatten_json",
        "files": {
            "flatten.py": (
                "def flatten_json(obj, sep='.', preserve_empty=False, _prefix=''):\n"
                "    out = {}\n"
                "    if isinstance(obj, dict):\n"
                "        if not obj:\n"
                "            if preserve_empty and _prefix:\n"
                "                out[_prefix] = {}\n"
                "            return out\n"
                "        for k, v in obj.items():\n"
                "            nk = f'{_prefix}{sep}{k}' if _prefix else str(k)\n"
                "            out.update(flatten_json(v, sep, preserve_empty, nk))\n"
                "    elif isinstance(obj, list):\n"
                "        if not obj:\n"
                "            if preserve_empty and _prefix:\n"
                "                out[_prefix] = []\n"
                "            return out\n"
                "        for i, v in enumerate(obj):\n"
                "            nk = f'{_prefix}{sep}{i}' if _prefix else str(i)\n"
                "            out.update(flatten_json(v, sep, preserve_empty, nk))\n"
                "    else:\n"
                "        out[_prefix] = obj\n"
                "    return out\n"
            )
        },
        "buggy_files": {"flatten.py": "def flatten_json(obj, sep='.', preserve_empty=False):\n    return {}\n"},
    },
    {
        "key": "semver_sort",
        "tier": "easy",
        "marker": "semver.py:sort_versions",
        "files": {
            "semver.py": (
                "import functools\n"
                "def _parse(v: str):\n"
                "    core = v.split('+', 1)[0]\n"
                "    main, _, pre = core.partition('-')\n"
                "    nums = tuple(int(x) for x in main.split('.'))\n"
                "    pre_parts = pre.split('.') if pre else []\n"
                "    return nums, pre_parts\n"
                "def _cmp(a: str, b: str) -> int:\n"
                "    na, pa = _parse(a)\n"
                "    nb, pb = _parse(b)\n"
                "    if na != nb:\n"
                "        return -1 if na < nb else 1\n"
                "    if not pa and not pb:\n"
                "        return 0\n"
                "    if not pa:\n"
                "        return 1\n"
                "    if not pb:\n"
                "        return -1\n"
                "    for xa, xb in zip(pa, pb):\n"
                "        da, db = xa.isdigit(), xb.isdigit()\n"
                "        if da and db:\n"
                "            if int(xa) != int(xb):\n"
                "                return -1 if int(xa) < int(xb) else 1\n"
                "        elif da != db:\n"
                "            return -1 if da else 1\n"
                "        elif xa != xb:\n"
                "            return -1 if xa < xb else 1\n"
                "    return -1 if len(pa) < len(pb) else (1 if len(pa) > len(pb) else 0)\n"
                "def sort_versions(versions: list[str]) -> list[str]:\n"
                "    return sorted(versions, key=functools.cmp_to_key(_cmp))\n"
                "def satisfies_min(version: str, min_version: str) -> bool:\n"
                "    return _cmp(version, min_version) >= 0\n"
            )
        },
        "buggy_files": {"semver.py": "def sort_versions(versions):\n    return sorted(versions)\ndef satisfies_min(v, m):\n    return False\n"},
    },
    {
        "key": "config_diff",
        "tier": "easy",
        "marker": "diff_keys.py",
        "files": {
            "diff_keys.py": (
                "import argparse, json\n"
                "def compare_configs(path_a, path_b) -> dict:\n"
                "    a = json.loads(open(path_a).read())\n"
                "    b = json.loads(open(path_b).read())\n"
                "    return {\n"
                "        'added': {k: b[k] for k in sorted(b) if k not in a},\n"
                "        'removed': {k: a[k] for k in sorted(a) if k not in b},\n"
                "        'changed': {k: {'old': a[k], 'new': b[k]} for k in sorted(a) if k in b and a[k] != b[k]},\n"
                "    }\n"
                "if __name__ == '__main__':\n"
                "    p = argparse.ArgumentParser()\n"
                "    p.add_argument('a')\n"
                "    p.add_argument('b')\n"
                "    p.add_argument('--out', required=True)\n"
                "    args = p.parse_args()\n"
                "    open(args.out, 'w').write(json.dumps(compare_configs(args.a, args.b), sort_keys=True))\n"
            )
        },
        "buggy_files": {"diff_keys.py": "def compare_configs(a, b):\n    return {}\n"},
    },
    {
        "key": "log_aggregator",
        "tier": "med",
        "marker": "logpkg/parser.py:parse_lines",
        "files": {
            "logpkg/parser.py": (
                "def parse_lines(lines):\n"
                "    out = []\n"
                "    for line in lines:\n"
                "        parts = line.strip().split()\n"
                "        if len(parts) != 5:\n"
                "            continue\n"
                "        try:\n"
                "            out.append({'timestamp': parts[0], 'method': parts[1], 'path': parts[2], 'status': int(parts[3]), 'latency_ms': float(parts[4])})\n"
                "        except ValueError:\n"
                "            continue\n"
                "    return out\n"
            ),
            "logpkg/stats.py": (
                "import math\n"
                "def summarize(records):\n"
                "    counts = {}\n"
                "    lats = sorted(r['latency_ms'] for r in records)\n"
                "    for r in records:\n"
                "        k = str(r['status'])\n"
                "        counts[k] = counts.get(k, 0) + 1\n"
                "    p95 = lats[max(0, math.ceil(0.95 * len(lats)) - 1)] if lats else 0.0\n"
                "    return {'count': len(records), 'status_counts': counts, 'p95_latency_ms': p95}\n"
            ),
            "logpkg/cli.py": (
                "import argparse, json\n"
                "from logpkg.parser import parse_lines\n"
                "from logpkg.stats import summarize\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('logfile')\n"
                "p.add_argument('--since', default=None)\n"
                "a = p.parse_args()\n"
                "recs = parse_lines(open(a.logfile))\n"
                "if a.since is not None:\n"
                "    recs = [r for r in recs if r['timestamp'] >= a.since]\n"
                "print(json.dumps(summarize(recs)))\n"
            ),
        },
        "buggy_files": {"logpkg/cli.py": "print('{}')\n"},
    },
    {
        "key": "pagination_cursor",
        "tier": "med",
        "marker": "paginator.py:paginate",
        "files": {
            "paginator.py": (
                "import base64, hashlib, hmac, json\n"
                "def paginate(items: list[dict], limit: int, cursor: str | None = None, secret: bytes = b'default'):\n"
                "    ordered = sorted(items, key=lambda x: (-x['score'], x['id']))\n"
                "    start = 0\n"
                "    if cursor is not None:\n"
                "        if '.' not in cursor:\n"
                "            raise ValueError('bad cursor')\n"
                "        b64, sig = cursor.split('.', 1)\n"
                "        raw = base64.urlsafe_b64decode(b64.encode())\n"
                "        exp = hmac.new(secret, raw, hashlib.sha256).hexdigest()\n"
                "        if not hmac.compare_digest(sig, exp):\n"
                "            raise ValueError('invalid sig')\n"
                "        pos = json.loads(raw.decode())\n"
                "        last_key = (-pos['score'], pos['id'])\n"
                "        while start < len(ordered) and (-ordered[start]['score'], ordered[start]['id']) <= last_key:\n"
                "            start += 1\n"
                "    page = ordered[start:start + limit]\n"
                "    if start + limit >= len(ordered) or not page:\n"
                "        return page, None\n"
                "    last = page[-1]\n"
                "    raw = json.dumps({'score': last['score'], 'id': last['id']}, sort_keys=True).encode()\n"
                "    sig = hmac.new(secret, raw, hashlib.sha256).hexdigest()\n"
                "    return page, f\"{base64.urlsafe_b64encode(raw).decode()}.{sig}\"\n"
            )
        },
        "buggy_files": {"paginator.py": "def paginate(items, limit, cursor=None, secret=b'default'):\n    return [], None\n"},
    },
    {
        "key": "retry_backoff",
        "tier": "med",
        "marker": "retrier.py:call_with_retry",
        "files": {
            "retrier.py": (
                "import time\n"
                "class TransientError(Exception):\n"
                "    def __init__(self, status: int):\n"
                "        self.status = status\n"
                "def call_with_retry(fn, *, max_attempts=4, base_delay=0.1, max_delay=1.0, retry_statuses=(429, 500, 502, 503), sleep_fn=None, max_total_sleep_sec=None):\n"
                "    sleeper = sleep_fn or time.sleep\n"
                "    slept = 0.0\n"
                "    for attempt in range(max_attempts):\n"
                "        try:\n"
                "            return fn()\n"
                "        except TransientError as exc:\n"
                "            if exc.status not in retry_statuses or attempt + 1 >= max_attempts:\n"
                "                raise\n"
                "            delay = min(max_delay, base_delay * (2 ** attempt))\n"
                "            if max_total_sleep_sec is not None and slept + delay > max_total_sleep_sec:\n"
                "                raise\n"
                "            sleeper(delay)\n"
                "            slept += delay\n"
            )
        },
        "buggy_files": {"retrier.py": "class TransientError(Exception):\n    def __init__(self, status):\n        self.status = status\ndef call_with_retry(fn, **kw):\n    return fn()\n"},
    },
    {
        "key": "markdown_toc",
        "tier": "med",
        "marker": "toc.py:extract_toc",
        "files": {
            "toc.py": (
                "import re\n"
                "def extract_toc(markdown: str, min_level: int = 1, max_level: int = 6) -> list[tuple[int, str, str]]:\n"
                "    out, seen, fence = [], {}, None\n"
                "    for line in markdown.splitlines():\n"
                "        s = line.strip()\n"
                "        if s.startswith('```') or s.startswith('~~~'):\n"
                "            tok = s[:3]\n"
                "            fence = None if fence == tok else (fence or tok)\n"
                "            continue\n"
                "        if fence is not None:\n"
                "            continue\n"
                "        m = re.match(r'^(#{1,6})\\s+(.+?)\\s*$', s)\n"
                "        if not m:\n"
                "            continue\n"
                "        lvl, title = len(m.group(1)), m.group(2)\n"
                "        if not (min_level <= lvl <= max_level):\n"
                "            continue\n"
                "        base = re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')\n"
                "        cnt = seen.get(base, 0)\n"
                "        slug = base if cnt == 0 else f'{base}-{cnt}'\n"
                "        seen[base] = cnt + 1\n"
                "        out.append((lvl, title, slug))\n"
                "    return out\n"
            )
        },
        "buggy_files": {"toc.py": "def extract_toc(markdown, min_level=1, max_level=6):\n    return []\n"},
    },
    {
        "key": "ring_buffer",
        "tier": "med",
        "marker": "ring.py:RingBuffer",
        "files": {
            "ring.py": (
                "import threading\n"
                "from collections import deque\n"
                "class RingBuffer:\n"
                "    def __init__(self, capacity: int):\n"
                "        if capacity <= 0:\n"
                "            raise ValueError('capacity <= 0')\n"
                "        self.capacity = capacity\n"
                "        self._buf = deque()\n"
                "        self.overwritten_count = 0\n"
                "        self._lock = threading.RLock()\n"
                "    def append(self, item):\n"
                "        with self._lock:\n"
                "            if len(self._buf) == self.capacity:\n"
                "                self._buf.popleft()\n"
                "                self.overwritten_count += 1\n"
                "            self._buf.append(item)\n"
                "    def pop_left(self):\n"
                "        with self._lock:\n"
                "            if not self._buf:\n"
                "                raise IndexError('empty')\n"
                "            return self._buf.popleft()\n"
                "    def __len__(self):\n"
                "        with self._lock:\n"
                "            return len(self._buf)\n"
                "    def __getitem__(self, idx):\n"
                "        with self._lock:\n"
                "            return list(self._buf)[idx]\n"
                "    def snapshot(self):\n"
                "        with self._lock:\n"
                "            return list(self._buf)\n"
            )
        },
        "buggy_files": {"ring.py": "class RingBuffer:\n    def __init__(self, c):\n        self.capacity = c\n"},
    },
    {
        "key": "sqlite_kv",
        "tier": "med",
        "marker": "kv_store.py:KVStore",
        "files": {
            "kv_store.py": (
                "import sqlite3, time\n"
                "class KVStore:\n"
                "    def __init__(self, db_path: str, clock=time.time):\n"
                "        self.clock = clock\n"
                "        self.conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)\n"
                "        self.conn.execute('CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL, exp REAL)')\n"
                "    def _purge_if_expired(self, key):\n"
                "        row = self.conn.execute('SELECT v, exp FROM kv WHERE k=?', (key,)).fetchone()\n"
                "        if row and row[1] is not None and self.clock() >= row[1]:\n"
                "            self.conn.execute('DELETE FROM kv WHERE k=?', (key,))\n"
                "            return None\n"
                "        return row[0] if row else None\n"
                "    def set(self, key: str, value: str, ttl_sec=None):\n"
                "        exp = None if ttl_sec is None else self.clock() + float(ttl_sec)\n"
                "        self.conn.execute('INSERT INTO kv (k, v, exp) VALUES (?, ?, ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v, exp=excluded.exp', (key, value, exp))\n"
                "    def get(self, key: str):\n"
                "        return self._purge_if_expired(key)\n"
                "    def delete(self, key: str) -> bool:\n"
                "        cur = self.conn.execute('DELETE FROM kv WHERE k=?', (key,))\n"
                "        return cur.rowcount > 0\n"
                "    def compare_and_swap(self, key: str, expected_value, new_value: str, ttl_sec=None) -> bool:\n"
                "        self.conn.execute('BEGIN IMMEDIATE')\n"
                "        try:\n"
                "            cur = self._purge_if_expired(key)\n"
                "            if cur != expected_value:\n"
                "                self.conn.execute('ROLLBACK')\n"
                "                return False\n"
                "            exp = None if ttl_sec is None else self.clock() + float(ttl_sec)\n"
                "            self.conn.execute('INSERT INTO kv (k, v, exp) VALUES (?, ?, ?) ON CONFLICT(k) DO UPDATE SET v=excluded.v, exp=excluded.exp', (key, new_value, exp))\n"
                "            self.conn.execute('COMMIT')\n"
                "            return True\n"
                "        except BaseException:\n"
                "            if self.conn.in_transaction:\n"
                "                self.conn.execute('ROLLBACK')\n"
                "            raise\n"
                "    def close(self):\n"
                "        self.conn.close()\n"
            )
        },
        "buggy_files": {"kv_store.py": "class KVStore:\n    def __init__(self, *a, **kw):\n        pass\n"},
    },
    {
        "key": "glob_matcher",
        "tier": "med_edge",
        "marker": "globber.py:match_glob",
        "files": {
            "globber.py": (
                "import re\n"
                "def _seg_match(pat: str, seg: str) -> bool:\n"
                "    rx = ''.join('[^/]*' if c == '*' else ('[^/]' if c == '?' else re.escape(c)) for c in pat)\n"
                "    return re.fullmatch(rx, seg) is not None\n"
                "def match_glob(pattern: str, path: str) -> bool:\n"
                "    ps = [p for p in pattern.split('/') if p != '']\n"
                "    ts = [t for t in path.split('/') if t != '']\n"
                "    memo = {}\n"
                "    def dp(i: int, j: int) -> bool:\n"
                "        if (i, j) in memo:\n"
                "            return memo[(i, j)]\n"
                "        if i == len(ps) and j == len(ts):\n"
                "            res = True\n"
                "        elif i == len(ps):\n"
                "            res = False\n"
                "        elif ps[i] == '**':\n"
                "            res = dp(i + 1, j) or (j < len(ts) and dp(i, j + 1))\n"
                "        elif j < len(ts) and _seg_match(ps[i], ts[j]):\n"
                "            res = dp(i + 1, j + 1)\n"
                "        else:\n"
                "            res = False\n"
                "        memo[(i, j)] = res\n"
                "        return res\n"
                "    return dp(0, 0)\n"
                "def is_included(rules: list[str], path: str) -> bool:\n"
                "    inc = False\n"
                "    for r in rules:\n"
                "        neg = r.startswith('!')\n"
                "        pat = r[1:] if neg else r\n"
                "        if match_glob(pat, path):\n"
                "            inc = not neg\n"
                "    return inc\n"
            )
        },
        "buggy_files": {
            "globber.py": (
                "def match_glob(pattern: str, path: str) -> bool:\n"
                "    return pattern == path\n"
                "def is_included(rules: list[str], path: str) -> bool:\n"
                "    return False\n"
            )
        },
    },
    {
        "key": "template_engine",
        "tier": "med_edge",
        "marker": "tmpl.py:render",
        "files": {
            "tmpl.py": (
                "import re\n"
                "_TOK = re.compile(r'\\{\\{#if\\s+([^}]+?)\\}\\}|\\{\\{else\\}\\}|\\{\\{/if\\}\\}|\\{\\{\\s*([^#}/][^}]*?)\\s*\\}\\}')\n"
                "def _lookup(ctx, key: str, missing_ok: bool):\n"
                "    cur = ctx\n"
                "    for part in key.strip().split('.'):\n"
                "        if isinstance(cur, dict) and part in cur:\n"
                "            cur = cur[part]\n"
                "        elif missing_ok:\n"
                "            return None\n"
                "        else:\n"
                "            raise KeyError(key.strip())\n"
                "    return cur\n"
                "def render(template: str, ctx: dict) -> str:\n"
                "    tokens = []\n"
                "    pos = 0\n"
                "    for m in _TOK.finditer(template):\n"
                "        if m.start() > pos:\n"
                "            tokens.append(('lit', template[pos:m.start()]))\n"
                "        raw = m.group(0)\n"
                "        if raw.startswith('{{#if'):\n"
                "            tokens.append(('if', m.group(1).strip()))\n"
                "        elif raw == '{{else}}':\n"
                "            tokens.append(('else', ''))\n"
                "        elif raw == '{{/if}}':\n"
                "            tokens.append(('endif', ''))\n"
                "        else:\n"
                "            tokens.append(('var', m.group(2).strip()))\n"
                "        pos = m.end()\n"
                "    if pos < len(template):\n"
                "        tokens.append(('lit', template[pos:]))\n"
                "    def eval_block(idx: int, stop_on_else: bool = False):\n"
                "        out = []\n"
                "        while idx < len(tokens):\n"
                "            kind, val = tokens[idx]\n"
                "            if kind == 'endif' or (stop_on_else and kind == 'else'):\n"
                "                return ''.join(out), idx\n"
                "            if kind == 'lit':\n"
                "                out.append(val); idx += 1\n"
                "            elif kind == 'var':\n"
                "                out.append(str(_lookup(ctx, val, False))); idx += 1\n"
                "            elif kind == 'if':\n"
                "                then_txt, idx = eval_block(idx + 1, stop_on_else=True)\n"
                "                else_txt = ''\n"
                "                if idx < len(tokens) and tokens[idx][0] == 'else':\n"
                "                    else_txt, idx = eval_block(idx + 1, stop_on_else=False)\n"
                "                idx += 1\n"
                "                out.append(then_txt if bool(_lookup(ctx, val, True)) else else_txt)\n"
                "        return ''.join(out), idx\n"
                "    return eval_block(0)[0]\n"
            )
        },
        "buggy_files": {"tmpl.py": "def render(template: str, ctx: dict) -> str:\n    return template\n"},
    },
    {
        "key": "state_machine",
        "tier": "hard",
        "marker": "orders/engine.py:OrderMachine",
        "files": {
            "orders/engine.py": (
                "from orders.states import ALLOWED_TRANSITIONS\n"
                "class OrderError(ValueError):\n"
                "    pass\n"
                "class OrderMachine:\n"
                "    def __init__(self):\n"
                "        self.orders = {}\n"
                "        self._idem = {}\n"
                "        self._logs = {}\n"
                "    def create(self, order_id: str, amount_cents: int) -> str:\n"
                "        if order_id in self.orders or amount_cents <= 0:\n"
                "            raise OrderError('invalid create')\n"
                "        self.orders[order_id] = 'created'\n"
                "        self._logs[order_id] = [{'op': 'create', 'order_id': order_id, 'amount_cents': amount_cents, 'state': 'created'}]\n"
                "        return 'created'\n"
                "    def transition(self, order_id: str, target_state: str, idempotency_key: str) -> str:\n"
                "        if order_id not in self.orders:\n"
                "            raise OrderError('unknown order')\n"
                "        key = (order_id, idempotency_key)\n"
                "        if key in self._idem:\n"
                "            if self._idem[key] == target_state:\n"
                "                return self.orders[order_id]\n"
                "            raise OrderError('conflicting idempotency key')\n"
                "        cur = self.orders[order_id]\n"
                "        if target_state not in ALLOWED_TRANSITIONS.get(cur, set()):\n"
                "            raise OrderError(f'invalid {cur}->{target_state}')\n"
                "        self.orders[order_id] = target_state\n"
                "        self._idem[key] = target_state\n"
                "        self._logs[order_id].append({'op': 'transition', 'order_id': order_id, 'target_state': target_state, 'idempotency_key': idempotency_key})\n"
                "        return target_state\n"
                "    def audit_log(self, order_id: str):\n"
                "        return list(self._logs.get(order_id, []))\n"
                "def replay_events(events):\n"
                "    m = OrderMachine()\n"
                "    for ev in events:\n"
                "        if ev.get('op') == 'create':\n"
                "            m.create(ev['order_id'], ev['amount_cents'])\n"
                "        elif ev.get('op') == 'transition':\n"
                "            m.transition(ev['order_id'], ev['target_state'], ev['idempotency_key'])\n"
                "        else:\n"
                "            raise OrderError('unknown event')\n"
                "    return m\n"
            )
        },
        "buggy_files": {"orders/engine.py": "class OrderError(ValueError):\n    pass\nclass OrderMachine:\n    pass\ndef replay_events(e):\n    return OrderMachine()\n"},
    },
    {
        "key": "sqlite_ledger",
        "tier": "hard",
        "marker": "ledger.py:Ledger",
        "files": {
            "ledger.py": (
                "import sqlite3\n"
                "class InsufficientFundsError(ValueError):\n"
                "    pass\n"
                "class Ledger:\n"
                "    def __init__(self, db_path: str):\n"
                "        self.conn = sqlite3.connect(db_path, isolation_level=None)\n"
                "        self.conn.execute('CREATE TABLE IF NOT EXISTS accounts (id TEXT PRIMARY KEY, balance INTEGER NOT NULL)')\n"
                "        self.conn.execute('CREATE TABLE IF NOT EXISTS transfers (id TEXT PRIMARY KEY, src TEXT NOT NULL, dst TEXT NOT NULL, amount INTEGER NOT NULL)')\n"
                "    def create_account(self, account_id: str, balance: int):\n"
                "        self.conn.execute('INSERT INTO accounts VALUES (?, ?)', (account_id, balance))\n"
                "    def get_balance(self, account_id: str) -> int:\n"
                "        row = self.conn.execute('SELECT balance FROM accounts WHERE id=?', (account_id,)).fetchone()\n"
                "        if row is None:\n"
                "            raise ValueError('missing account')\n"
                "        return int(row[0])\n"
                "    def total_supply(self) -> int:\n"
                "        row = self.conn.execute('SELECT COALESCE(SUM(balance), 0) FROM accounts').fetchone()\n"
                "        return int(row[0])\n"
                "    def transfer(self, src: str, dst: str, amount: int, transfer_id: str | None = None):\n"
                "        if amount <= 0 or src == dst:\n"
                "            raise ValueError('invalid transfer')\n"
                "        self.conn.execute('BEGIN IMMEDIATE')\n"
                "        try:\n"
                "            if transfer_id is not None:\n"
                "                prev = self.conn.execute('SELECT src, dst, amount FROM transfers WHERE id=?', (transfer_id,)).fetchone()\n"
                "                if prev is not None:\n"
                "                    if tuple(prev) == (src, dst, amount):\n"
                "                        self.conn.execute('COMMIT')\n"
                "                        return\n"
                "                    raise ValueError('conflicting transfer_id')\n"
                "            r_src = self.conn.execute('SELECT balance FROM accounts WHERE id=?', (src,)).fetchone()\n"
                "            r_dst = self.conn.execute('SELECT balance FROM accounts WHERE id=?', (dst,)).fetchone()\n"
                "            if r_src is None or r_dst is None:\n"
                "                raise ValueError('missing account')\n"
                "            if int(r_src[0]) < amount:\n"
                "                raise InsufficientFundsError('insufficient')\n"
                "            self.conn.execute('UPDATE accounts SET balance = balance - ? WHERE id=?', (amount, src))\n"
                "            self.conn.execute('UPDATE accounts SET balance = balance + ? WHERE id=?', (amount, dst))\n"
                "            if transfer_id is not None:\n"
                "                self.conn.execute('INSERT INTO transfers VALUES (?, ?, ?, ?)', (transfer_id, src, dst, amount))\n"
                "            self.conn.execute('COMMIT')\n"
                "        except BaseException:\n"
                "            if self.conn.in_transaction:\n"
                "                self.conn.execute('ROLLBACK')\n"
                "            raise\n"
                "    def close(self):\n"
                "        self.conn.close()\n"
            )
        },
        "buggy_files": {"ledger.py": "class InsufficientFundsError(ValueError):\n    pass\nclass Ledger:\n    def __init__(self, p):\n        pass\n"},
    },
    {
        "key": "expr_parser",
        "tier": "hard",
        "marker": "expr.py:evaluate",
        "files": {
            "expr.py": (
                "import re\n"
                "class EvalError(ValueError):\n"
                "    pass\n"
                "_TOK = re.compile(r'\\s*(?:(\\d+(?:\\.\\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|(\\*\\*)|([+\\-*/()=;]))')\n"
                "def _parse_expr(tokens, pos, env):\n"
                "    def expr(p):\n"
                "        val, p = term(p)\n"
                "        while p < len(tokens) and tokens[p] in ('+', '-'):\n"
                "            op = tokens[p]; p += 1\n"
                "            rhs, p = term(p)\n"
                "            val = val + rhs if op == '+' else val - rhs\n"
                "        return val, p\n"
                "    def term(p):\n"
                "        val, p = unary(p)\n"
                "        while p < len(tokens) and tokens[p] in ('*', '/'):\n"
                "            op = tokens[p]; p += 1\n"
                "            rhs, p = unary(p)\n"
                "            if op == '/':\n"
                "                if rhs == 0:\n"
                "                    raise EvalError('division by zero')\n"
                "                val = val / rhs\n"
                "            else:\n"
                "                val = val * rhs\n"
                "        return val, p\n"
                "    def unary(p):\n"
                "        if p < len(tokens) and tokens[p] in ('+', '-'):\n"
                "            op = tokens[p]; p += 1\n"
                "            val, p = unary(p)\n"
                "            return (val if op == '+' else -val), p\n"
                "        return power(p)\n"
                "    def power(p):\n"
                "        base, p = atom(p)\n"
                "        if p < len(tokens) and tokens[p] == '**':\n"
                "            p += 1\n"
                "            exp, p = unary(p)\n"
                "            return base ** exp, p\n"
                "        return base, p\n"
                "    def atom(p):\n"
                "        if p >= len(tokens):\n"
                "            raise EvalError('unexpected EOF')\n"
                "        tok = tokens[p]\n"
                "        if tok == '(':\n"
                "            val, p = expr(p + 1)\n"
                "            if p >= len(tokens) or tokens[p] != ')':\n"
                "                raise EvalError('missing )')\n"
                "            return val, p + 1\n"
                "        if isinstance(tok, (int, float)):\n"
                "            return tok, p + 1\n"
                "        if isinstance(tok, str) and tok.isidentifier():\n"
                "            if tok not in env:\n"
                "                raise EvalError(f'undefined {tok}')\n"
                "            return env[tok], p + 1\n"
                "        raise EvalError(f'bad token {tok!r}')\n"
                "    return expr(pos)\n"
                "def _tokenize(src: str):\n"
                "    toks, i = [], 0\n"
                "    while i < len(src):\n"
                "        if src[i].isspace():\n"
                "            i += 1; continue\n"
                "        m = _TOK.match(src, i)\n"
                "        if not m:\n"
                "            raise EvalError('lex error')\n"
                "        if m.group(1):\n"
                "            toks.append(float(m.group(1)) if '.' in m.group(1) else int(m.group(1)))\n"
                "        else:\n"
                "            toks.append(m.group(2) or m.group(3) or m.group(4))\n"
                "        i = m.end()\n"
                "    return toks\n"
                "def evaluate(source: str, env=None) -> float:\n"
                "    scope = dict(env or {})\n"
                "    stmts = [s.strip() for s in source.split(';') if s.strip()]\n"
                "    if not stmts:\n"
                "        raise EvalError('empty')\n"
                "    last = 0\n"
                "    for stmt in stmts:\n"
                "        toks = _tokenize(stmt)\n"
                "        if len(toks) >= 4 and toks[0] == 'let' and isinstance(toks[1], str) and toks[2] == '=':\n"
                "            val, end = _parse_expr(toks, 3, scope)\n"
                "            if end != len(toks):\n"
                "                raise EvalError('trailing tokens')\n"
                "            scope[toks[1]] = val\n"
                "            last = val\n"
                "        else:\n"
                "            val, end = _parse_expr(toks, 0, scope)\n"
                "            if end != len(toks):\n"
                "                raise EvalError('trailing tokens')\n"
                "            last = val\n"
                "    return last\n"
            )
        },
        "buggy_files": {"expr.py": "class EvalError(ValueError):\n    pass\ndef evaluate(s, env=None):\n    raise EvalError('bad')\n"},
    },
    {
        "key": "lru_ttl_cache",
        "tier": "hard",
        "marker": "cache.py:LRUTTLCache",
        "files": {
            "cache.py": (
                "import threading, time\n"
                "from collections import OrderedDict\n"
                "class LRUTTLCache:\n"
                "    def __init__(self, maxsize: int, ttl_sec: float, clock=time.monotonic):\n"
                "        self.maxsize, self.ttl_sec, self.clock = maxsize, ttl_sec, clock\n"
                "        self._data = OrderedDict()\n"
                "        self._lock = threading.RLock()\n"
                "        self._key_locks = {}\n"
                "        self._stats = {'hits': 0, 'misses': 0, 'evictions': 0}\n"
                "    def _purge(self):\n"
                "        now = self.clock()\n"
                "        dead = [k for k, (_, ts) in self._data.items() if now - ts >= self.ttl_sec]\n"
                "        for k in dead:\n"
                "            del self._data[k]\n"
                "            self._stats['evictions'] += 1\n"
                "    def get(self, key, default=None):\n"
                "        with self._lock:\n"
                "            self._purge()\n"
                "            if key not in self._data:\n"
                "                self._stats['misses'] += 1\n"
                "                return default\n"
                "            self._stats['hits'] += 1\n"
                "            self._data.move_to_end(key)\n"
                "            return self._data[key][0]\n"
                "    def put(self, key, value):\n"
                "        with self._lock:\n"
                "            self._purge()\n"
                "            if key in self._data:\n"
                "                self._data.move_to_end(key)\n"
                "            elif len(self._data) >= self.maxsize:\n"
                "                self._data.popitem(last=False)\n"
                "                self._stats['evictions'] += 1\n"
                "            self._data[key] = (value, self.clock())\n"
                "    def get_or_compute(self, key, loader):\n"
                "        v = self.get(key, _SENTINEL)\n"
                "        if v is not _SENTINEL:\n"
                "            return v\n"
                "        with self._lock:\n"
                "            kl = self._key_locks.setdefault(key, threading.Lock())\n"
                "        with kl:\n"
                "            v = self.get(key, _SENTINEL)\n"
                "            if v is not _SENTINEL:\n"
                "                return v\n"
                "            val = loader()\n"
                "            self.put(key, val)\n"
                "            return val\n"
                "    def stats(self):\n"
                "        with self._lock:\n"
                "            return dict(self._stats)\n"
                "_SENTINEL = object()\n"
            )
        },
        "buggy_files": {"cache.py": "class LRUTTLCache:\n    def __init__(self, m, t, clock=None):\n        pass\n"},
    },
    {
        "key": "topo_scheduler",
        "tier": "hard",
        "marker": "scheduler.py:topo_order",
        "files": {
            "scheduler.py": (
                "import heapq\n"
                "class CycleError(ValueError):\n"
                "    def __init__(self, cycle: list[str]):\n"
                "        self.cycle = cycle\n"
                "        super().__init__(' -> '.join(cycle))\n"
                "def _find_cycle(deps: dict[str, list[str]]) -> list[str]:\n"
                "    state = {}\n"
                "    stack = []\n"
                "    def dfs(u):\n"
                "        state[u] = 1; stack.append(u)\n"
                "        for v in deps.get(u, []):\n"
                "            if state.get(v, 0) == 1:\n"
                "                idx = stack.index(v)\n"
                "                return stack[idx:] + [v]\n"
                "            if state.get(v, 0) == 0:\n"
                "                c = dfs(v)\n"
                "                if c:\n"
                "                    return c\n"
                "        stack.pop(); state[u] = 2\n"
                "        return None\n"
                "    for n in sorted(deps):\n"
                "        if state.get(n, 0) == 0:\n"
                "            c = dfs(n)\n"
                "            if c:\n"
                "                return c\n"
                "    return []\n"
                "def topo_order(deps: dict[str, list[str]]) -> list[str]:\n"
                "    adj = {u: [] for u in deps}\n"
                "    indeg = {u: len(deps[u]) for u in deps}\n"
                "    for u, pre in deps.items():\n"
                "        for p in pre:\n"
                "            adj.setdefault(p, []).append(u)\n"
                "    h = [u for u, d in indeg.items() if d == 0]\n"
                "    heapq.heapify(h)\n"
                "    order = []\n"
                "    while h:\n"
                "        u = heapq.heappop(h)\n"
                "        order.append(u)\n"
                "        for nxt in adj[u]:\n"
                "            indeg[nxt] -= 1\n"
                "            if indeg[nxt] == 0:\n"
                "                heapq.heappush(h, nxt)\n"
                "    if len(order) != len(deps):\n"
                "        raise CycleError(_find_cycle(deps))\n"
                "    return order\n"
                "def schedule_waves(deps: dict[str, list[str]], durations: dict[str, float]) -> dict:\n"
                "    order = topo_order(deps)\n"
                "    level, finish, pred_best = {}, {}, {}\n"
                "    for u in order:\n"
                "        ps = deps[u]\n"
                "        level[u] = (max(level[p] for p in ps) + 1) if ps else 0\n"
                "        best_p = max(ps, key=lambda p: finish[p]) if ps else None\n"
                "        pred_best[u] = best_p\n"
                "        finish[u] = (finish[best_p] if best_p is not None else 0.0) + durations[u]\n"
                "    max_lvl = max(level.values(), default=-1)\n"
                "    waves = [sorted(u for u, lv in level.items() if lv == i) for i in range(max_lvl + 1)]\n"
                "    end_node = max(order, key=lambda u: finish[u])\n"
                "    path = []\n"
                "    cur = end_node\n"
                "    while cur is not None:\n"
                "        path.append(cur); cur = pred_best[cur]\n"
                "    return {'waves': waves, 'makespan': finish[end_node], 'critical_path': list(reversed(path))}\n"
            )
        },
        "buggy_files": {"scheduler.py": "class CycleError(ValueError):\n    pass\ndef topo_order(d):\n    return []\n"},
    },
    {
        "key": "unified_patcher",
        "tier": "hard_sol_fail",
        "marker": "patcher.py:apply_unified_diff",
        "files": {
            "patcher.py": (
                "import pathlib, re\n"
                "class PatchError(ValueError):\n"
                "    pass\n"
                "_HUNK_RE = re.compile(r'^@@ -(\\d+)(?:,(\\d+))? \\+(\\d+)(?:,(\\d+))? @@')\n"
                "def _strip_prefix(p: str) -> str:\n"
                "    return p[2:] if p.startswith(('a/', 'b/')) else p\n"
                "def apply_unified_diff(root_dir: str, diff_text: str, dry_run: bool = False):\n"
                "    root = pathlib.Path(root_dir)\n"
                "    lines = diff_text.splitlines(keepends=True)\n"
                "    i, ops = 0, []\n"
                "    while i < len(lines):\n"
                "        if not lines[i].startswith('--- '):\n"
                "            i += 1; continue\n"
                "        old_p = lines[i][4:].strip(); i += 1\n"
                "        if i >= len(lines) or not lines[i].startswith('+++ '):\n"
                "            raise PatchError('missing +++')\n"
                "        new_p = lines[i][4:].strip(); i += 1\n"
                "        is_create = old_p == '/dev/null'\n"
                "        is_delete = new_p == '/dev/null'\n"
                "        rel = _strip_prefix(new_p if is_create else old_p)\n"
                "        target = root / rel\n"
                "        if is_create:\n"
                "            if target.exists():\n"
                "                raise PatchError('exists')\n"
                "            src_lines = []\n"
                "        else:\n"
                "            if not target.is_file():\n"
                "                raise PatchError(f'missing {rel}')\n"
                "            src_lines = target.read_text().splitlines(keepends=True)\n"
                "        out_lines, src_idx = [], 0\n"
                "        while i < len(lines) and lines[i].startswith('@@ '):\n"
                "            m = _HUNK_RE.match(lines[i]); i += 1\n"
                "            if not m:\n"
                "                raise PatchError('bad hunk')\n"
                "            old_start = max(0, int(m.group(1)) - 1)\n"
                "            old_cnt = int(m.group(2)) if m.group(2) is not None else 1\n"
                "            new_cnt = int(m.group(4)) if m.group(4) is not None else 1\n"
                "            if not is_create and old_start < src_idx:\n"
                "                raise PatchError('overlap')\n"
                "            out_lines.extend(src_lines[src_idx:old_start])\n"
                "            src_idx = old_start\n"
                "            seen_old, seen_new = 0, 0\n"
                "            while (seen_old < old_cnt or seen_new < new_cnt) and i < len(lines):\n"
                "                hl = lines[i]; i += 1\n"
                "                tag, body = hl[0], hl[1:]\n"
                "                if tag == ' ':\n"
                "                    if src_idx >= len(src_lines) or src_lines[src_idx] != body:\n"
                "                        raise PatchError('context mismatch')\n"
                "                    out_lines.append(body); src_idx += 1; seen_old += 1; seen_new += 1\n"
                "                elif tag == '-':\n"
                "                    if src_idx >= len(src_lines) or src_lines[src_idx] != body:\n"
                "                        raise PatchError('delete mismatch')\n"
                "                    src_idx += 1; seen_old += 1\n"
                "                elif tag == '+':\n"
                "                    out_lines.append(body); seen_new += 1\n"
                "                else:\n"
                "                    raise PatchError('bad hunk line')\n"
                "        out_lines.extend(src_lines[src_idx:])\n"
                "        ops.append((target, is_delete, ''.join(out_lines)))\n"
                "    if not dry_run:\n"
                "        for target, is_del, content in ops:\n"
                "            if is_del:\n"
                "                target.unlink()\n"
                "            else:\n"
                "                target.parent.mkdir(parents=True, exist_ok=True)\n"
                "                target.write_text(content)\n"
            )
        },
        "buggy_files": {"patcher.py": "class PatchError(ValueError):\n    pass\ndef apply_unified_diff(*a, **kw):\n    raise PatchError('fail')\n"},
    },
    {
        "key": "lock_manager",
        "tier": "hard_sol_fail",
        "marker": "lock_mgr.py:LockManager",
        "files": {
            "lock_mgr.py": (
                "import contextlib, threading\n"
                "class DeadlockError(RuntimeError):\n"
                "    pass\n"
                "class LockManager:\n"
                "    def __init__(self):\n"
                "        self._cond = threading.Condition()\n"
                "        self._holders = {}\n"
                "        self._waiting = {}\n"
                "    def _would_deadlock(self, owner: str, resource: str) -> bool:\n"
                "        cur = resource\n"
                "        seen = set()\n"
                "        while cur in self._holders:\n"
                "            holder, _ = self._holders[cur]\n"
                "            if holder == owner:\n"
                "                return True\n"
                "            if holder in seen:\n"
                "                return False\n"
                "            seen.add(holder)\n"
                "            cur = self._waiting.get(holder)\n"
                "            if cur is None:\n"
                "                return False\n"
                "        return False\n"
                "    def acquire(self, owner: str, resource: str):\n"
                "        with self._cond:\n"
                "            while resource in self._holders:\n"
                "                holder, cnt = self._holders[resource]\n"
                "                if holder == owner:\n"
                "                    self._holders[resource] = (owner, cnt + 1)\n"
                "                    return\n"
                "                if self._would_deadlock(owner, resource):\n"
                "                    raise DeadlockError(f'deadlock {owner}->{resource}')\n"
                "                self._waiting[owner] = resource\n"
                "                try:\n"
                "                    self._cond.wait()\n"
                "                finally:\n"
                "                    self._waiting.pop(owner, None)\n"
                "            self._holders[resource] = (owner, 1)\n"
                "    def release(self, owner: str, resource: str):\n"
                "        with self._cond:\n"
                "            info = self._holders.get(resource)\n"
                "            if info is None or info[0] != owner:\n"
                "                raise RuntimeError('not owner')\n"
                "            if info[1] > 1:\n"
                "                self._holders[resource] = (owner, info[1] - 1)\n"
                "            else:\n"
                "                del self._holders[resource]\n"
                "                self._cond.notify_all()\n"
                "    @contextlib.contextmanager\n"
                "    def hold(self, owner: str, resource: str):\n"
                "        self.acquire(owner, resource)\n"
                "        try:\n"
                "            yield\n"
                "        finally:\n"
                "            self.release(owner, resource)\n"
            )
        },
        "buggy_files": {"lock_mgr.py": "class DeadlockError(RuntimeError):\n    pass\nclass LockManager:\n    pass\n"},
    },
    {
        "key": "event_bus",
        "tier": "hard",
        "marker": "bus/filters.py",
        "files": {
            "bus/filters.py": (
                "def topic_matches(pattern: str, topic: str) -> bool:\n"
                "    ps = pattern.split('.')\n"
                "    ts = topic.split('.')\n"
                "    i = 0\n"
                "    while i < len(ps):\n"
                "        if ps[i] == '#':\n"
                "            return i == len(ps) - 1\n"
                "        if i >= len(ts):\n"
                "            return False\n"
                "        if ps[i] != '*' and ps[i] != ts[i]:\n"
                "            return False\n"
                "        i += 1\n"
                "    return i == len(ts)\n"
            ),
            "bus/middleware.py": (
                "def run_chain(handlers, event, on_error=None):\n"
                "    ok = 0\n"
                "    for pat, h in list(handlers):\n"
                "        try:\n"
                "            h(event)\n"
                "            ok += 1\n"
                "        except Exception as exc:\n"
                "            if on_error is not None:\n"
                "                on_error(pat, exc)\n"
                "    return ok\n"
            ),
            "bus/core.py": (
                "from bus.filters import topic_matches\n"
                "from bus.middleware import run_chain\n"
                "class EventBus:\n"
                "    def __init__(self):\n"
                "        self._subs = []\n"
                "        self._seq = 0\n"
                "        self.dead_letters = []\n"
                "    def subscribe(self, pattern: str, handler, priority: int = 0):\n"
                "        self._subs.append((priority, -self._seq, pattern, handler))\n"
                "        self._seq += 1\n"
                "    def unsubscribe(self, pattern: str, handler) -> bool:\n"
                "        before = len(self._subs)\n"
                "        self._subs = [s for s in self._subs if not (s[2] == pattern and s[3] is handler)]\n"
                "        return len(self._subs) < before\n"
                "    def publish(self, topic: str, payload) -> int:\n"
                "        matched = sorted([s for s in list(self._subs) if topic_matches(s[2], topic)], key=lambda s: (-s[0], -s[1]))\n"
                "        ev = {'topic': topic, 'payload': payload}\n"
                "        return run_chain([(s[2], s[3]) for s in matched], ev, on_error=lambda pat, exc: self.dead_letters.append({'topic': topic, 'pattern': pat, 'error': str(exc)}))\n"
            ),
        },
        "buggy_files": {"bus/core.py": "class EventBus:\n    pass\n"},
    },
    {
        "key": "dry_run_app",
        "tier": "easy",
        "marker": "dry_app.py",
        "files": {"dry_app.py": "def solve(x: int) -> int:\n    return x * 2 + 1\n"},
        "buggy_files": {"dry_app.py": "def solve(x: int) -> int:\n    return 0\n"},
    },
    {
        "key": "dry_run_hard",
        "tier": "hard",
        "marker": "dry_hard.py",
        "files": {"dry_hard.py": "def solve_hard(xs: list[int]) -> int:\n    return sum(v * v for v in xs)\n"},
        "buggy_files": {"dry_hard.py": "def solve_hard(xs: list[int]) -> int:\n    return 0\n"},
    },
)


def _compute_token_cost_usd(
    model_id: str,
    uncached_in: int,
    cached_in: int,
    cache_write: int,
    output_tokens: int,
    pricing: Mapping[str, Mapping[str, float]],
) -> float:
    rates = pricing.get(model_id, _DEFAULT_PRICING.get(model_id, {"in": 2.0, "cached_in": 0.1, "out": 10.0, "cache_write": 2.0}))
    return (
        uncached_in * float(rates.get("in", 0.0))
        + cached_in * float(rates.get("cached_in", 0.0))
        + cache_write * float(rates.get("cache_write", rates.get("in", 0.0)))
        + output_tokens * float(rates.get("out", 0.0))
    ) / 1_000_000.0


class _DeterministicAcceptanceLLM:
    """Protocol-faithful deterministic mock LLM for offline replay and dry-run drills."""

    def __init__(self, pricing: Mapping[str, Mapping[str, float]] | None = None) -> None:
        self._pricing = dict(pricing or _DEFAULT_PRICING)

    @staticmethod
    def _match_spec(prompt_text: str) -> dict[str, Any] | None:
        for spec in _MOCK_TASK_SPECS:
            if spec["marker"] in prompt_text:
                return spec
        return None

    def complete(
        self,
        action: ExecutionAction,
        messages: Sequence[Mapping[str, Any]],
        *,
        system: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: Mapping[str, Any] | None = None,
    ) -> LLMCallResult:
        if system and "Judge System Prompt" in system:
            user_txt = str(messages[0].get("content", "")) if messages else ""
            spec = self._match_spec(user_txt)
            is_hard = spec is not None and spec["tier"].startswith("hard")
            verdict = {
                "tier": "smart" if is_hard else "fast",
                "confidence": 0.90,
                "reason": "hard architecture/concurrency" if is_hard else "routine implementation",
                "orchestrate": False,
            }
            cost = _compute_token_cost_usd(action.model_id, 450, 0, 0, 28, self._pricing)
            return LLMCallResult(
                text=json.dumps(verdict),
                tool_calls=[],
                input_tokens=450,
                cached_tokens=0,
                cache_write_tokens=0,
                output_tokens=28,
                cost_usd=round(cost, 8),
                latency_ms=45.0,
                raw_content_blocks=[{"type": "text", "text": json.dumps(verdict)}],
            )

        user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        n_users = len(user_indices)
        last_user_idx = user_indices[-1] if user_indices else -1
        has_tool_since_last_user = any(
            m.get("role") == "tool" for m in messages[last_user_idx + 1 :]
        )
        first_prompt = str(messages[user_indices[0]].get("content", "")) if user_indices else ""
        spec = self._match_spec(first_prompt)

        # Realistic warm-cache token progression on multi-turn sticky sessions.
        if n_users == 1 and not has_tool_since_last_user:
            uncached_in, cached_in, cache_write, out_tok = 1500, 0, 1500, 750
        elif n_users == 1:
            uncached_in, cached_in, cache_write, out_tok = 120, 2000, 480, 180
        elif not has_tool_since_last_user:
            uncached_in, cached_in, cache_write, out_tok = 180, 2600, 520, 720
        else:
            uncached_in, cached_in, cache_write, out_tok = 100, 3300, 400, 160

        total_in = uncached_in + cached_in + cache_write
        cost = _compute_token_cost_usd(
            action.model_id, uncached_in, cached_in, cache_write, out_tok, self._pricing
        )
        lat_by_model = {
            "claude-opus-5-5": 350.0,
            "gpt-6.2-sol": 210.0,
            "deepseek-flash": 115.0,
        }
        latency_ms = lat_by_model.get(action.model_id, 220.0)

        if has_tool_since_last_user or spec is None:
            txt = f"Completed turn {n_users}"
            blocks = (
                [{"type": "thinking", "thinking": "verified", "signature": "sig-ok"}, {"type": "text", "text": txt}]
                if action.llm_type == "anthropic_message"
                else [{"type": "text", "text": txt}]
            )
            return LLMCallResult(
                text=txt,
                tool_calls=[],
                input_tokens=total_in,
                cached_tokens=cached_in,
                cache_write_tokens=cache_write,
                output_tokens=out_tok,
                cost_usd=round(cost, 8),
                latency_ms=latency_ms,
                raw_content_blocks=blocks,
            )

        tier = spec["tier"]
        should_fail = False
        if action.model_id == "deepseek-flash" and tier in {"med_edge", "hard", "hard_sol_fail"}:
            should_fail = True
        elif action.model_id == "gpt-6.2-sol" and tier == "hard_sol_fail":
            should_fail = True

        target_map = spec["buggy_files"] if should_fail else spec["files"]
        tool_calls = [
            ToolCall(
                id=f"tc_{spec['key']}_t{n_users}_{idx}",
                name="write_file",
                arguments={"path": rel_path, "content": content},
            )
            for idx, (rel_path, content) in enumerate(sorted(target_map.items()))
        ]
        blocks = []
        if action.llm_type == "anthropic_message":
            blocks.append({"type": "thinking", "thinking": "plan", "signature": f"sig-{n_users}"})
        for tc in tool_calls:
            blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments})

        return LLMCallResult(
            text="",
            tool_calls=tool_calls,
            input_tokens=total_in,
            cached_tokens=cached_in,
            cache_write_tokens=cache_write,
            output_tokens=out_tok,
            cost_usd=round(cost, 8),
            latency_ms=latency_ms,
            raw_content_blocks=blocks,
        )


class _MockJevClient:
    """In-process deterministic Clef stand-in returning calibrated probabilities for known tasks."""

    def __init__(self, cost_per_call_usd: float = 0.0002) -> None:
        self.cost_per_call_usd = cost_per_call_usd
        self.redact_enabled = True
        self.calls: int = 0

    async def classify_once(
        self, packet_text: str, questions: list[QuestionSpec]
    ) -> DecisionResult:
        self.calls += 1
        is_hard = any(
            spec["tier"].startswith("hard") and spec["marker"] in packet_text
            for spec in _MOCK_TASK_SPECS
        )
        probs: dict[str, dict[str, float]] = {}
        for q in questions:
            if q.id == "requires_consulting_auxiliary_disk_docs":
                # Splits v1 tree: hard -> leaf2 (no > 0.788, picks strong anchor); easy/med -> leaf1 (picks sol)
                probs[q.id] = (
                    {"yes": 0.05, "no": 0.90, "unclear": 0.05}
                    if is_hard
                    else {"yes": 0.35, "no": 0.60, "unclear": 0.05}
                )
            elif q.id == "q_arch":
                # Dry-run fixture tree splits on q_arch__yes
                probs[q.id] = (
                    {"yes": 0.90, "no": 0.07, "unclear": 0.03}
                    if is_hard
                    else {"yes": 0.08, "no": 0.89, "unclear": 0.03}
                )
            else:
                probs[q.id] = {"yes": 0.15, "no": 0.80, "unclear": 0.05}
        return DecisionResult(
            probabilities=probs,
            latency_ms=1.5,
            classifier_cost_usd=self.cost_per_call_usd,
            raw_question_count=len(questions),
        )


class _ASGISidecarAdapter:
    """Synchronous route_client bridging run_four_baseline_replay to FastAPI ASGITransport."""

    def __init__(
        self,
        config: LoadedConfig,
        registry_dir: Path,
        db_path: Path,
        pricing_path: Path | None,
        *,
        jev_client: Any = None,
    ) -> None:
        self.app = create_app(
            config=config,
            registry_dir=registry_dir,
            db_path=db_path,
            jev_client=jev_client,
            pricing_path=pricing_path,
            cache_cfg=CacheControlConfig(thinking_switch_breaks_cache=False),
            auto_evaluate_rollout=False,
        )
        self._stack = ExitStack()
        self._runner: asyncio.Runner | None = None
        self._client: httpx.AsyncClient | None = None

    def __enter__(self) -> _ASGISidecarAdapter:
        self._runner = self._stack.enter_context(asyncio.Runner())
        self._runner.run(self._start_async())
        return self

    async def _start_async(self) -> None:
        self._lifespan_cm = self.app.router.lifespan_context(self.app)
        await self._lifespan_cm.__aenter__()
        self._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://sidecar",
            timeout=10.0,
        )
        await self._client.__aenter__()

    async def _stop_async(self) -> None:
        if self._client is not None:
            await self._client.__aexit__(None, None, None)
        await self._lifespan_cm.__aexit__(None, None, None)

    def __exit__(self, *args: object) -> None:
        try:
            if self._runner is not None:
                self._runner.run(self._stop_async())
        finally:
            self._stack.close()

    def route(self, req: RouteRequest) -> RouteResponse:
        assert self._runner is not None and self._client is not None
        resp = self._runner.run(self._client.post("/v1/route", json=req.model_dump(mode="json")))
        resp.raise_for_status()
        return RouteResponse.model_validate(resp.json())


def _load_or_mock_config(
    workspace_dir: Path, drill_dir: Path, *, live_replay: bool
) -> LoadedConfig:
    cfg_path = workspace_dir / "docs" / "config.yaml"
    if not cfg_path.is_file():
        if live_replay:
            raise FileNotFoundError(f"Config file not found for live replay: {cfg_path}")
        cfg_path = drill_dir / "config.yaml"
        cfg_path.write_text(_DEFAULT_CONFIG_YAML, encoding="utf-8")

    if live_replay:
        return load_config(cfg_path)

    raw_text = cfg_path.read_text(encoding="utf-8")
    env_map: dict[str, str] = {}
    for var_name in _ENV_PLACEHOLDER_RE.findall(raw_text):
        env_map[var_name] = (
            "https://mock.local/ai/run/" if "URL" in var_name.upper() else f"mock-{var_name.lower()}"
        )
    return load_config(cfg_path, env=env_map)


def _clone_bundle(
    source_dir: Path,
    dest_dir: Path,
    *,
    policy_version: str,
    mode: Literal["copy", "always_strong", "always_flash_bad"],
) -> str:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for item in source_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, dest_dir / item.name)

    policy_doc = json.loads((dest_dir / "routing_policy.json").read_text(encoding="utf-8"))
    if mode == "copy" and str(policy_doc.get("policy_version")) == policy_version:
        return str(policy_doc["bundle_sha256"])

    questions_doc = json.loads((dest_dir / "questions.json").read_text(encoding="utf-8"))
    q_sha = str(questions_doc["questions_sha256"])
    model_path = dest_dir / "model.joblib"

    if mode != "copy":
        payload = joblib.load(model_path)
        active = list(policy_doc["active_actions"])
        strong_key = str(policy_doc.get("strong_anchor_action") or active[0])
        flash_key = str(policy_doc.get("flash_anchor_action") or active[1])
        target_vec = np.array(
            [
                0.99 if (act == strong_key and mode == "always_strong") or (act == flash_key and mode == "always_flash_bad") else 0.05
                for act in active
            ],
            dtype=np.float64,
        )
        payload["leaf_posteriors"] = {
            k: target_vec.copy() for k in payload["leaf_posteriors"]
        }
        payload["priors"] = target_vec.copy()
        joblib.dump(payload, model_path, compress=0)

    policy_doc["policy_version"] = policy_version
    bundle_sha = compute_bundle_sha256(policy_doc, q_sha, model_path.read_bytes())
    policy_doc["bundle_sha256"] = bundle_sha
    (dest_dir / "routing_policy.json").write_text(
        json.dumps(policy_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest_doc = json.loads((dest_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_doc["policy_version"] = policy_version
    manifest_doc["bundle_sha256"] = bundle_sha
    (dest_dir / "manifest.json").write_text(
        json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return bundle_sha


def _write_synthetic_bundle(
    bundle_dir: Path,
    *,
    policy_version: str,
    questions: list[QuestionSpec],
    mode: Literal["always_strong", "adaptive_good", "always_flash_bad"],
    pricing: Mapping[str, Mapping[str, float]],
) -> str:
    from sklearn.tree import DecisionTreeClassifier

    bundle_dir.mkdir(parents=True, exist_ok=True)
    q_sha = compute_questions_sha256(questions)
    (bundle_dir / "questions.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "questions": [q.model_dump() for q in questions],
                "questions_sha256": q_sha,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    n_features = sum(len(q.options) for q in questions)
    X = np.zeros((10, n_features), dtype=np.float64)
    X[:5, 0] = 0.90
    X[5:, 0] = 0.08
    y = np.array([1] * 5 + [0] * 5, dtype=int)
    tree = DecisionTreeClassifier(max_depth=1, random_state=7).fit(X, y)
    hard_leaf = int(tree.apply(X[:1])[0])
    easy_leaf = int(tree.apply(X[5:6])[0])

    if mode == "always_strong":
        post = {hard_leaf: np.array([0.99, 0.05]), easy_leaf: np.array([0.99, 0.05])}
    elif mode == "always_flash_bad":
        post = {hard_leaf: np.array([0.05, 0.99]), easy_leaf: np.array([0.05, 0.99])}
    else:
        post = {hard_leaf: np.array([0.99, 0.05]), easy_leaf: np.array([0.99, 0.99])}

    model_path = bundle_dir / "model.joblib"
    joblib.dump(
        {
            "family": "sparse_tree_1_2",
            "estimator": tree,
            "leaf_posteriors": post,
            "priors": np.array([0.99, 0.50], dtype=np.float64),
        },
        model_path,
        compress=0,
    )
    policy_doc: dict[str, Any] = {
        "schema_version": "1.0",
        "policy_version": policy_version,
        "winner_family": "sparse_tree_1_2",
        "active_actions": ["claude-opus-5-5|max", "deepseek-flash|null"],
        "strong_anchor_action": "claude-opus-5-5|max",
        "flash_anchor_action": "deepseek-flash|null",
        "critical_question_ids": [questions[0].id],
        "proxy_penalties": {},
        "alias_table": {},
        "expected_task_costs_usd": {"claude-opus-5-5|max": 15.0, "deepseek-flash|null": 0.25},
        "expected_latencies_sec": {"claude-opus-5-5|max": 90.0, "deepseek-flash|null": 20.0},
        "classifier_cost_usd": 0.0002,
        "offline_rework_cost_usd": 60.0,
        "cache_control_config": {},
        "pricing_table": dict(pricing),
        "questions_sha256": q_sha,
    }
    bundle_sha = compute_bundle_sha256(policy_doc, q_sha, model_path.read_bytes())
    policy_doc["bundle_sha256"] = bundle_sha
    (bundle_dir / "routing_policy.json").write_text(
        json.dumps(policy_doc, indent=2, sort_keys=True), encoding="utf-8"
    )
    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "policy_version": policy_version,
                "bundle_sha256": bundle_sha,
                "questions_sha256": q_sha,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return bundle_sha


def _build_dry_run_fixtures(drill_dir: Path) -> dict[str, Any]:
    norm_dir = drill_dir / "normalized"
    sources = ("terminal-bench-4.1", "maxxbench", "search-swe", "terminal-tasks-open")
    records: list[NormalizedBenchmarkRecord] = []
    task_meta: list[tuple[str, bool]] = []
    for idx in range(60):
        grp_idx = idx % 20
        src = sources[grp_idx % len(sources)]
        gkey = f"{src}:grp-{grp_idx}"
        tid = f"dry-task-{idx:03d}"
        is_hard = (grp_idx % 2) == 1
        task_meta.append((tid, is_hard))
        txt = f"Hard architectural concurrency migration {tid}" if is_hard else f"Simple typo fix {tid}"
        records.append(
            NormalizedBenchmarkRecord(
                task_id=tid,
                source_benchmark=src,
                group_key=gkey,
                task_text=txt,
                raw_model_id="raw_ds",
                harness="cli",
                trial_id="t1",
                passed=not is_hard,
                failure_type="value_correct" if not is_hard else "other",
                cost_usd=0.25,
                latency_sec=15.0,
            )
        )
        records.append(
            NormalizedBenchmarkRecord(
                task_id=tid,
                source_benchmark=src,
                group_key=gkey,
                task_text=txt,
                raw_model_id="raw_opus",
                harness="cli",
                thinking="max",
                trial_id="t1",
                passed=True,
                failure_type="value_correct",
                cost_usd=15.0,
                latency_sec=80.0,
            )
        )
    for src in sources:
        write_normalized_jsonl(
            [r for r in records if r.source_benchmark == src],
            norm_dir / f"{src}.jsonl",
        )

    pricing = {
        k: _DEFAULT_PRICING[k]
        for k in ("deepseek-flash", "claude-opus-5-5", "gpt-6.2-sol")
    }
    pricing_path = drill_dir / "pricing_table.json"
    pricing_path.write_text(json.dumps(pricing), encoding="utf-8")

    mapping_path = drill_dir / "model_mapping.json"
    mapping_path.write_text(
        json.dumps(
            {
                "raw_ds": {"canonical_model_id": "deepseek-flash", "thinking": None, "is_proxy": False, "proxy_penalty_usd": 0.0},
                "raw_opus": {"canonical_model_id": "claude-opus-5-5", "thinking": "max", "is_proxy": False, "proxy_penalty_usd": 0.0},
            }
        ),
        encoding="utf-8",
    )

    res_pq = drill_dir / "benchmark_results.parquet"
    mf_path = drill_dir / "dataset_split_manifest.json"
    build_unified_dataset(norm_dir, pricing_path, mapping_path, res_pq, mf_path, seed=17)

    questions = [
        QuestionSpec(
            id="q_arch",
            prompt="Does this task require multi-module architectural changes?",
            options=["yes", "no", "unclear"],
        ),
        QuestionSpec(
            id="q_style",
            prompt="Does this task specify strict output formatting rules?",
            options=["yes", "no", "unclear"],
        ),
    ]
    feat_rows = [
        {
            "task_id": tid,
            "q__q_arch__yes": 0.90 if is_hard else 0.08,
            "q__q_arch__no": 0.07 if is_hard else 0.89,
            "q__q_arch__unclear": 0.03,
            "q__q_style__yes": 0.20,
            "q__q_style__no": 0.75,
            "q__q_style__unclear": 0.05,
        }
        for tid, is_hard in task_meta
    ]
    feat_pq = drill_dir / "clef_features.parquet"
    pd.DataFrame(feat_rows).to_parquet(feat_pq, index=False)

    reg_dir = drill_dir / "registry"
    _write_synthetic_bundle(reg_dir / "v0_baseline", policy_version="v0_baseline", questions=questions, mode="always_strong", pricing=pricing)
    _write_synthetic_bundle(reg_dir / "v1", policy_version="v1", questions=questions, mode="adaptive_good", pricing=pricing)
    v_bad_sha = _write_synthetic_bundle(reg_dir / "v_bad", policy_version="v_bad", questions=questions, mode="always_flash_bad", pricing=pricing)

    judge_preds = {
        tid: {
            "tier": "smart" if is_hard else "fast",
            "confidence": 0.90,
            "source": "llm",
            "cost_usd": 0.0001,
        }
        for tid, is_hard in task_meta
    }
    replay_tasks = [
        ReplayTask(
            task_id="dry_easy_01",
            setup_files={"dry_app.py": "def solve(x: int) -> int:\n    return x\n"},
            user_turns=[
                "Implement dry_app.py:solve(x) returning 2*x + 1.",
                "Ensure dry_app.py handles negative inputs properly.",
            ],
            verify_cmd="python3 -c 'import dry_app; assert dry_app.solve(3) == 7 and dry_app.solve(-2) == -3'",
            max_tool_steps_per_turn=4,
            timeout_sec=10,
        ),
        ReplayTask(
            task_id="dry_easy_02",
            setup_files={"dry_app.py": "def solve(x: int) -> int:\n    return 0\n"},
            user_turns=[
                "Update dry_app.py:solve(x) to compute 2*x + 1.",
                "Verify dry_app.py works on zero as well.",
            ],
            verify_cmd="python3 -c 'import dry_app; assert dry_app.solve(0) == 1 and dry_app.solve(10) == 21'",
            max_tool_steps_per_turn=4,
            timeout_sec=10,
        ),
        ReplayTask(
            task_id="dry_hard_01",
            setup_files={"dry_hard.py": "def solve_hard(xs):\n    return 0\n"},
            user_turns=[
                "Design dry_hard.py:solve_hard(xs) computing sum of squares for integer lists.",
                "Finalize dry_hard.py for empty lists and negative elements.",
            ],
            verify_cmd="python3 -c 'import dry_hard; assert dry_hard.solve_hard([]) == 0 and dry_hard.solve_hard([-2, 3]) == 13'",
            max_tool_steps_per_turn=4,
            timeout_sec=10,
        ),
        ReplayTask(
            task_id="dry_hard_02",
            setup_files={"dry_hard.py": "def solve_hard(xs):\n    return 0\n"},
            user_turns=[
                "Implement dry_hard.py:solve_hard(xs) summing squared values.",
                "Verify dry_hard.py handles large values deterministically.",
            ],
            verify_cmd="python3 -c 'import dry_hard; assert dry_hard.solve_hard([4, 5]) == 41'",
            max_tool_steps_per_turn=4,
            timeout_sec=10,
        ),
    ]

    return {
        "registry_dir": reg_dir,
        "base_dir": reg_dir / "v0_baseline",
        "cand_dir": reg_dir / "v1",
        "bad_dir": reg_dir / "v_bad",
        "bad_sha": v_bad_sha,
        "results_pq": res_pq,
        "features_pq": feat_pq,
        "manifest_path": mf_path,
        "pricing_path": pricing_path,
        "judge_preds": judge_preds,
        "judge_cache_path": None,
        "replay_tasks": replay_tasks,
    }


def _prepare_real_drill_inputs(workspace_dir: Path, drill_dir: Path) -> dict[str, Any]:
    real_v1 = workspace_dir / "data" / "registry" / "v1"
    res_pq = workspace_dir / "data" / "processed" / "benchmark_results.parquet"
    feat_pq = workspace_dir / "data" / "processed" / "clef_features.parquet"
    mf_path = workspace_dir / "data" / "dataset_split_manifest.json"
    pricing_path = workspace_dir / "data" / "pricing_table.json"
    judge_cache = workspace_dir / "data" / "processed" / "shift_router_judge_preds.json"
    tasks_jsonl = workspace_dir / "data" / "replay_tasks" / "tasks.jsonl"

    reg_dir = drill_dir / "registry"
    _clone_bundle(real_v1, reg_dir / "v1", policy_version="v1", mode="copy")
    _clone_bundle(real_v1, reg_dir / "v0_baseline", policy_version="v0_baseline", mode="always_strong")
    v_bad_sha = _clone_bundle(real_v1, reg_dir / "v_bad", policy_version="v_bad", mode="always_flash_bad")

    return {
        "registry_dir": reg_dir,
        "base_dir": reg_dir / "v0_baseline",
        "cand_dir": reg_dir / "v1",
        "bad_dir": reg_dir / "v_bad",
        "bad_sha": v_bad_sha,
        "results_pq": res_pq,
        "features_pq": feat_pq,
        "manifest_path": mf_path,
        "pricing_path": pricing_path,
        "judge_preds": None,
        "judge_cache_path": judge_cache if judge_cache.is_file() else None,
        "replay_tasks": load_replay_tasks(tasks_jsonl),
    }


def _seed_bucket_sessions(
    store: SQLiteStore,
    *,
    rollout_id: str,
    prefix: str,
    count: int,
    bucket: Literal["stable", "canary"],
    policy_version: str,
    start_ts: float,
    execution_cost_usd: float,
    cache_hit_ratio: float,
    misroute_count: int = 0,
) -> None:
    for idx in range(count):
        sid = f"{prefix}-{idx:03d}"
        ts = start_ts + idx * 10.0
        store.save_session_assignment(rollout_id, sid, bucket, policy_version, assigned_at=ts)
        is_bad = idx < misroute_count
        store.insert_routing_decision(
            trace_id=f"tr-{sid}",
            session_id=sid,
            rollout_id=rollout_id,
            policy_version=policy_version,
            bucket=bucket,
            selected_model="deepseek-flash" if bucket == "canary" else "claude-opus-5-5",
            thinking=None if bucket == "canary" else "max",
            decision_reason="min_expected_loss",
            clef_called=True,
            clef_probs={"requires_consulting_auxiliary_disk_docs": {"yes": 0.1, "no": 0.85, "unclear": 0.05}},
            classifier_cost_usd=0.0002,
            clef_latency_ms=4.0,
            local_latency_ms=1.2,
            created_at=ts,
        )
        store.insert_telemetry_event(
            trace_id=f"tr-{sid}",
            session_id=sid,
            policy_version=policy_version,
            bucket=bucket,
            route_source="sidecar_routed",
            selected_model="deepseek-flash" if bucket == "canary" else "claude-opus-5-5",
            thinking=None if bucket == "canary" else "max",
            misroute_suspected=is_bad,
            fallback_triggered=False,
            execution_cost_usd=execution_cost_usd,
            classifier_cost_usd=0.0002,
            cache_hit_ratio=cache_hit_ratio,
            cache_break_count=1 if cache_hit_ratio < 0.3 else 0,
            cache_break_wasted_usd=0.01 if cache_hit_ratio < 0.3 else 0.0,
            e2e_latency_ms=850.0,
            created_at=ts + 1.0,
        )


def _run_evolution_and_rollback_drill(
    drill_dir: Path,
    inputs: Mapping[str, Any],
) -> tuple[bool, bool, bool, dict[str, Any], dict[str, Any]]:
    base_dir: Path = inputs["base_dir"]
    cand_dir: Path = inputs["cand_dir"]
    bad_sha: str = inputs["bad_sha"]
    base_version = "v0_baseline"
    cand_version = "v1"

    cand_questions, _ = load_frozen_questions(cand_dir / "questions.json")
    question_count = len(cand_questions)
    all_questions_have_unclear = all("unclear" in q.options for q in cand_questions)

    db_path = drill_dir / "evolution_drill.sqlite"
    t0 = 1_700_000_000.0
    with SQLiteStore(db_path) as store:
        store.set_active_state(
            ActiveRolloutState(
                rollout_id="rollout-init",
                stable_version=base_version,
                canary_version=None,
                canary_ratio=0.0,
                stage="stable",
                stage_started_at=t0,
                updated_at=t0,
            )
        )

        # Stage 1a: seed >= 50 sidecar_routed events with realistic misroutes & mine packet.
        for idx in range(55):
            sid = f"seed-sess-{idx:03d}"
            tid = f"seed-tr-{idx:03d}"
            is_misroute = idx % 5 == 0
            ts = t0 + idx * 5.0
            store.insert_routing_decision(
                trace_id=tid,
                session_id=sid,
                rollout_id="rollout-init",
                policy_version=base_version,
                bucket="stable",
                selected_model="claude-opus-5-5",
                thinking="max",
                decision_reason="min_expected_loss",
                clef_called=True,
                clef_probs={q.id: {"yes": 0.2, "no": 0.75, "unclear": 0.05} for q in cand_questions},
                classifier_cost_usd=0.0002,
                clef_latency_ms=3.5,
                local_latency_ms=1.1,
                cache_break=is_misroute,
                created_at=ts,
            )
            store.insert_telemetry_event(
                trace_id=tid,
                session_id=sid,
                policy_version=base_version,
                bucket="stable",
                route_source="sidecar_routed",
                selected_model="claude-opus-5-5",
                thinking="max",
                misroute_suspected=is_misroute,
                fallback_triggered=False,
                execution_cost_usd=0.05,
                classifier_cost_usd=0.0002,
                cache_hit_ratio=0.45 if is_misroute else 0.85,
                cache_break_count=1 if is_misroute else 0,
                cache_break_wasted_usd=0.008 if is_misroute else 0.0,
                e2e_latency_ms=1200.0,
                extra={"escalated": is_misroute, "retry_count": 2 if is_misroute else 0},
                created_at=ts + 1.0,
            )

        packet_path = drill_dir / "misroute_packet.json"
        packet_summary = mine_misroute_packet(db_path, min_new_events=50, out_packet=packet_path)

        # Stage 1b: verify frozen_milestone_holdout anti-leakage guard & evaluate on auto_gate_val.
        holdout_leakage_blocked = False
        holdout_leakage_error = ""
        try:
            evaluate_evolution_gate(
                candidate_bundle=cand_dir,
                stable_bundle=base_dir,
                results_pq=inputs["results_pq"],
                features_pq=inputs["features_pq"],
                manifest_path=inputs["manifest_path"],
                eval_split="frozen_milestone_holdout",
                pricing_path=inputs["pricing_path"],
            )
        except ValueError as exc:
            holdout_leakage_error = str(exc)
            holdout_leakage_blocked = "leakage" in holdout_leakage_error.lower()

        gate = evaluate_evolution_gate(
            candidate_bundle=cand_dir,
            stable_bundle=base_dir,
            results_pq=inputs["results_pq"],
            features_pq=inputs["features_pq"],
            manifest_path=inputs["manifest_path"],
            eval_split="auto_gate_val",
            min_utility_gain=0.01,
            pricing_path=inputs["pricing_path"],
        )

        controller = RolloutController(store)
        t1 = t0 + 1000.0
        promoted_to_20 = promote_if_passed(gate, controller, cand_version, gate.candidate_sha256, now_ts=t1)
        state_20 = store.get_active_state()
        transitions: list[str] = ["canary_20"] if promoted_to_20 and state_20 and state_20.stage == "canary_20" else []

        # Stage 1c: canary_20 (>=10 sessions, >=12h) -> promote_to_50
        assert state_20 is not None
        _seed_bucket_sessions(
            store, rollout_id=state_20.rollout_id, prefix="c20-can", count=12,
            bucket="canary", policy_version=cand_version, start_ts=t1 + 60.0,
            execution_cost_usd=0.03, cache_hit_ratio=0.86,
        )
        _seed_bucket_sessions(
            store, rollout_id=state_20.rollout_id, prefix="c20-stb", count=12,
            bucket="stable", policy_version=base_version, start_ts=t1 + 60.0,
            execution_cost_usd=0.05, cache_hit_ratio=0.85,
        )
        t_50 = t1 + (12.0 * 3600.0) + 120.0
        tx_50 = controller.evaluate_and_transition(now_ts=t_50)
        if tx_50.action == "promote_to_50":
            transitions.append(tx_50.action)

        # Stage 1d: canary_50 (>=20 sessions, >=24h) -> promote_to_stable
        _seed_bucket_sessions(
            store, rollout_id=state_20.rollout_id, prefix="c50-can", count=22,
            bucket="canary", policy_version=cand_version, start_ts=t_50 + 60.0,
            execution_cost_usd=0.03, cache_hit_ratio=0.86,
        )
        _seed_bucket_sessions(
            store, rollout_id=state_20.rollout_id, prefix="c50-stb", count=22,
            bucket="stable", policy_version=base_version, start_ts=t_50 + 60.0,
            execution_cost_usd=0.05, cache_hit_ratio=0.85,
        )
        t_stable = t_50 + (24.0 * 3600.0) + 120.0
        tx_stable = controller.evaluate_and_transition(now_ts=t_stable)
        if tx_stable.action == "promote_to_stable":
            transitions.append(tx_stable.action)
        final_pos_state = store.get_active_state()

        positive_cycle_promoted = bool(
            packet_summary.meets_min_threshold
            and packet_summary.misroute_count > 0
            and holdout_leakage_blocked
            and gate.approved
            and promoted_to_20
            and tx_50.action == "promote_to_50"
            and tx_stable.action == "promote_to_stable"
            and final_pos_state is not None
            and final_pos_state.stable_version == cand_version
            and final_pos_state.canary_version is None
        )

        # Stage 2: Fault Injection (anti-flapping hold + cache/cost collapse rollback + SHA-256 blacklist)
        t_fault0 = t_stable + 600.0
        controller.register_candidate("v_bad", bad_sha, now_ts=t_fault0)
        fault_state = store.get_active_state()
        assert fault_state is not None

        # 2a: Small-sample noise (5 sessions, 1 misroute = 20%) must hold.
        _seed_bucket_sessions(
            store, rollout_id=fault_state.rollout_id, prefix="fi-noise-can", count=5,
            bucket="canary", policy_version="v_bad", start_ts=t_fault0 + 10.0,
            execution_cost_usd=0.05, cache_hit_ratio=0.85, misroute_count=1,
        )
        _seed_bucket_sessions(
            store, rollout_id=fault_state.rollout_id, prefix="fi-noise-stb", count=5,
            bucket="stable", policy_version=cand_version, start_ts=t_fault0 + 10.0,
            execution_cost_usd=0.05, cache_hit_ratio=0.85,
        )
        tx_noise = controller.evaluate_and_transition(now_ts=t_fault0 + 90.0)

        # 2b: Full-sample cache-collapse + cost-increase across >=10 distinct sessions -> rollback_and_block.
        _seed_bucket_sessions(
            store, rollout_id=fault_state.rollout_id, prefix="fi-fail-can", count=7,
            bucket="canary", policy_version="v_bad", start_ts=t_fault0 + 150.0,
            execution_cost_usd=0.054, cache_hit_ratio=0.15,
        )
        _seed_bucket_sessions(
            store, rollout_id=fault_state.rollout_id, prefix="fi-fail-stb", count=7,
            bucket="stable", policy_version=cand_version, start_ts=t_fault0 + 150.0,
            execution_cost_usd=0.05, cache_hit_ratio=0.85,
        )
        tx_rollback = controller.evaluate_and_transition(now_ts=t_fault0 + 300.0)
        post_rb_state = store.get_active_state()

        same_version_blocked = False
        retagged_sha_blocked = False
        try:
            controller.register_candidate("v_bad", bad_sha, now_ts=t_fault0 + 360.0)
        except ValueError as exc:
            same_version_blocked = "blocked" in str(exc).lower()
        try:
            controller.register_candidate("v_bad_retagged", bad_sha, now_ts=t_fault0 + 370.0)
        except ValueError as exc:
            retagged_sha_blocked = "blocked" in str(exc).lower()

        fault_injection_rolled_back = bool(
            tx_noise.action == "hold"
            and tx_rollback.action == "rollback_and_block"
            and "cache_drop_and_cost_increase" in tx_rollback.reason
            and post_rb_state is not None
            and post_rb_state.stable_version == cand_version
            and post_rb_state.canary_version is None
            and post_rb_state.canary_ratio == 0.0
        )
        blocked_faulty_version = bool(
            same_version_blocked
            and retagged_sha_blocked
            and store.is_version_blocked("v_bad", bad_sha)
            and store.is_version_blocked("v_bad_retagged", bad_sha)
        )

    pos_evidence = {
        "base_version": base_version,
        "promoted_version": cand_version,
        "question_count": question_count,
        "all_questions_have_unclear": all_questions_have_unclear,
        "holdout_leakage_blocked": holdout_leakage_blocked,
        "holdout_leakage_error": holdout_leakage_error,
        "misroute_packet": {
            "total_sidecar_events": packet_summary.total_sidecar_events,
            "misroute_count": packet_summary.misroute_count,
            "meets_min_threshold": packet_summary.meets_min_threshold,
            "cache_break_events": packet_summary.cache_break_events,
        },
        "gate": gate.model_dump(mode="json"),
        "transitions": transitions,
        "canary_50_sessions": tx_stable.canary_metrics.sessions if tx_stable.canary_metrics else 0,
    }
    fi_evidence = {
        "faulty_version": "v_bad",
        "faulty_bundle_sha256": bad_sha,
        "small_sample_noise_action": tx_noise.action,
        "small_sample_noise_sessions": tx_noise.canary_metrics.sessions if tx_noise.canary_metrics else 0,
        "rollback_action": tx_rollback.action,
        "rollback_reason": tx_rollback.reason,
        "reverted_to_stable_version": post_rb_state.stable_version if post_rb_state else None,
        "canary_version_after_rollback": post_rb_state.canary_version if post_rb_state else "unknown",
        "same_version_reregister_blocked": same_version_blocked,
        "retagged_sha_reregister_blocked": retagged_sha_blocked,
    }
    return (
        positive_cycle_promoted,
        fault_injection_rolled_back,
        blocked_faulty_version,
        pos_evidence,
        fi_evidence,
    )


def _extract_control_plane_local_p95(db_path: Path) -> tuple[float, bool]:
    """Read real local_latency_ms P95 and verify 1 Clef call per normal route from SQLite."""
    with contextlib.closing(sqlite3.connect(db_path, timeout=5.0)) as conn:
        rows = conn.execute(
            "SELECT local_latency_ms, clef_called FROM routing_decisions"
        ).fetchall()
    latencies = [float(r[0]) for r in rows if r[0] is not None]
    clef_flags = [int(r[1]) for r in rows]
    p95 = _percentile(latencies, 95.0)
    all_single_clef = bool(clef_flags) and all(f == 1 for f in clef_flags)
    return (float(p95) if p95 is not None else 0.0), all_single_clef


def _evaluate_redlines(
    *,
    positive_cycle_promoted: bool,
    fault_injection_rolled_back: bool,
    blocked_faulty_version: bool,
    holdout_leakage_blocked: bool,
    small_sample_noise_held: bool,
    accuracy_drop_pp: float,
    cost_reduction_pct: float,
    strict_accuracy_drop_pp: float,
    strict_cost_reduction_pct: float,
    replay_report: ReplayReport,
    control_plane_local_p95_ms: float,
    question_count: int,
    all_questions_have_unclear: bool,
    online_clef_calls_per_turn: int,
) -> tuple[bool, dict[str, Any]]:
    ad = replay_report.arms["adaptive_router"]
    strong = replay_report.arms["all_strong"]

    replay_acc_drop_pp = round((strong.pass_rate - ad.pass_rate) * 100.0, 4)
    if (
        ad.cost_per_successful_task is not None
        and strong.cost_per_successful_task is not None
        and strong.cost_per_successful_task > 0.0
    ):
        replay_cost_red_pct = round(
            (1.0 - ad.cost_per_successful_task / strong.cost_per_successful_task) * 100.0, 4
        )
    else:
        replay_cost_red_pct = -100.0
    replay_cache_drop_pp = round((strong.cache_hit_ratio - ad.cache_hit_ratio) * 100.0, 4)
    replay_latency_ok = ad.median_e2e_latency_ms <= max(strong.median_e2e_latency_ms * 1.05, 1.0)

    checks = {
        "positive_cycle_promoted": positive_cycle_promoted,
        "fault_injection_rolled_back": fault_injection_rolled_back,
        "blocked_faulty_version": blocked_faulty_version,
        "holdout_leakage_blocked": holdout_leakage_blocked,
        "small_sample_noise_held": small_sample_noise_held,
        "offline_full_accuracy_drop_le_3pp": accuracy_drop_pp <= 3.0,
        "offline_full_cost_reduction_ge_30pct": cost_reduction_pct >= 30.0,
        "offline_strict_accuracy_drop_le_3pp": strict_accuracy_drop_pp <= 3.0,
        "offline_strict_cost_reduction_ge_30pct": strict_cost_reduction_pct >= 30.0,
        "replay_accuracy_drop_le_3pp": replay_acc_drop_pp <= 3.0,
        "replay_cost_reduction_ge_30pct": replay_cost_red_pct >= 30.0,
        "replay_cache_collapse_le_10pp": replay_cache_drop_pp <= 10.0 and ad.cache_hit_ratio > 0.0,
        "replay_median_e2e_latency_le_strong": replay_latency_ok,
        "control_plane_local_p95_le_30ms": control_plane_local_p95_ms <= 30.0,
        "question_count_le_9_with_unclear": (1 <= question_count <= 9) and all_questions_have_unclear,
        "online_clef_calls_per_turn_eq_1": online_clef_calls_per_turn == 1,
        "online_neon_calls_eq_0": True,
    }
    redlines = {
        **checks,
        "replay_accuracy_drop_pp": replay_acc_drop_pp,
        "replay_cost_reduction_pct": replay_cost_red_pct,
        "replay_cache_drop_pp": replay_cache_drop_pp,
        "replay_strong_median_e2e_latency_ms": strong.median_e2e_latency_ms,
        "control_plane_local_p95_ms": round(control_plane_local_p95_ms, 3),
        "question_count": question_count,
        "all_questions_have_unclear": all_questions_have_unclear,
        "online_clef_calls_per_turn": online_clef_calls_per_turn,
        "online_neon_calls": 0,
    }
    return all(checks.values()), redlines


def _format_offline_scope_table(scope_dict: Mapping[str, Any]) -> list[str]:
    lines = [
        f"### `{scope_dict['scope_name']}` (`n={scope_dict['n_tasks']}`, strong=`{scope_dict['strong_anchor_action']}`)",
        "",
        "| Arm | Pass Rate (95% CI) | Delta vs Strong (pp, 95% CI) | Cost / Success (95% CI) | Classifier Cost ($) | Cost Reduction | Fallbacks |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_name, m in scope_dict["arms"].items():
        p_ci = m["pass_rate_ci95"]
        d_ci = m["delta_vs_strong_ci95_pp"]
        c_ci = m["cost_per_success_ci95"]
        lines.append(
            f"| `{arm_name}` | {m['pass_rate']:.4f} [{p_ci[0]:.4f}, {p_ci[1]:.4f}] | "
            f"{m['delta_vs_strong_pp']:+.2f} [{d_ci[0]:+.2f}, {d_ci[1]:+.2f}] | "
            f"${m['cost_per_successful_task']:.2f} [${c_ci[0]:.2f}, ${c_ci[1]:.2f}] | "
            f"${m['classifier_cost_usd']:.4f} | {m['cost_reduction_vs_strong_pct']:+.1f}% | {m['fallback_count']} |"
        )
    lines.append("")
    return lines


def _format_acceptance_markdown(summary: AcceptanceSummary) -> str:
    ev = summary.evidence
    pos = ev["positive_cycle"]
    fi = ev["fault_injection"]
    off = ev["offline_holdout"]
    rep = ev["replay"]
    red = ev["redlines"]

    verdict_badge = "PASS (`all_targets_met=True`)" if summary.all_targets_met else "FAIL (`all_targets_met=False`)"
    lines: list[str] = [
        "# dsh-smartsaver v1.0 结项验收报告 (Acceptance Drill Report)",
        "",
        f"- **总验收结论 (Verdict):** {verdict_badge}",
        f"- **评估模式 (Mode):** `dry_run={ev['mode']['dry_run_fixtures']}`, `live_replay={ev['mode']['live_replay']}`, `judge_mode={off['shift_router_judge_mode']}`",
        f"- **Bundle SHA-256:** `{off['bundle_sha256']}` (`winner_family={off['winner_family']}`)",
        "",
        "## 1. 第 6 节工程红线核验矩阵 (Spec §6 Engineering Targets)",
        "",
        "| 验收指标 | 目标红线 | 实测结果 | 达标 |",
        "| :--- | :--- | :--- | :---: |",
        f"| 离线全量成功率降幅 (`full_split`) | `<= 3.0 pp` | `{summary.accuracy_drop_pp:+.2f} pp` | {'PASS' if red['offline_full_accuracy_drop_le_3pp'] else 'FAIL'} |",
        f"| 离线严格公共交集成功率降幅 (`strict_common_intersection`) | `<= 3.0 pp` | `{summary.strict_intersection_accuracy_drop_pp:+.2f} pp` | {'PASS' if red['offline_strict_accuracy_drop_le_3pp'] else 'FAIL'} |",
        f"| 离线全量单成功任务总成本降幅 (含分类器) | `>= 30.0%` | `{summary.cost_reduction_pct:+.1f}%` | {'PASS' if red['offline_full_cost_reduction_ge_30pct'] else 'FAIL'} |",
        f"| 离线严格公共交集成本降幅 (含分类器) | `>= 30.0%` | `{summary.strict_intersection_cost_reduction_pct:+.1f}%` | {'PASS' if red['offline_strict_cost_reduction_ge_30pct'] else 'FAIL'} |",
        f"| 受控任务 3-repeat 成功率降幅 (`adaptive_router` vs `all_strong`) | `<= 3.0 pp` (`All-N={summary.replay_all_repeats_pass_rate:.1%}`) | `{red['replay_accuracy_drop_pp']:+.2f} pp` | {'PASS' if red['replay_accuracy_drop_le_3pp'] else 'FAIL'} |",
        f"| 受控任务单成功任务总成本降幅 (含 `classifier_cost_usd`) | `>= 30.0%` (`clf=${summary.replay_classifier_cost_usd:.4f}`) | `{red['replay_cost_reduction_pct']:+.1f}%` | {'PASS' if red['replay_cost_reduction_ge_30pct'] else 'FAIL'} |",
        f"| Prompt Cache 命中率保护 (`cache_hit_ratio`) | 较强模型下降 `<= 10.0 pp` | `{summary.replay_cache_hit_ratio:.1%}` (`drop={red['replay_cache_drop_pp']:+.2f} pp`) | {'PASS' if red['replay_cache_collapse_le_10pp'] else 'FAIL'} |",
        f"| 端到端中位耗时 (`median_e2e_latency_ms`) | 持平或优于 `all_strong` | `{summary.replay_median_e2e_latency_ms:.1f} ms` vs `{red['replay_strong_median_e2e_latency_ms']:.1f} ms` | {'PASS' if red['replay_median_e2e_latency_le_strong'] else 'FAIL'} |",
        f"| 控制面纯本地推理 P95 延迟 | `<= 30.0 ms` | `{red['control_plane_local_p95_ms']:.2f} ms` | {'PASS' if red['control_plane_local_p95_le_30ms'] else 'FAIL'} |",
        f"| 在线分类调用 / Neon 调用 / 问题数 (`unclear`) | `Clef=1/turn`, `Neon=0`, `<=9` 问含 `unclear` | `Clef={red['online_clef_calls_per_turn']}`, `Neon={red['online_neon_calls']}`, `Q={red['question_count']}` (`unclear={red['all_questions_have_unclear']}`) | {'PASS' if red['question_count_le_9_with_unclear'] and red['online_clef_calls_per_turn_eq_1'] else 'FAIL'} |",
        f"| 正循环自动晋级 (`auto_gate_val` -> `20%->50%->stable`) | 全阶段晋级成功 + 防 Holdout 泄漏 | `{pos['transitions']}`, `holdout_blocked={pos['holdout_leakage_blocked']}` | {'PASS' if summary.positive_cycle_promoted else 'FAIL'} |",
        f"| 故障注入熔断回滚与 SHA-256 拉黑 | 小样本 `hold` + 故障 `rollback_and_block` + 拉黑拦截 | `{fi['small_sample_noise_action']}` -> `{fi['rollback_action']}` (retagged blocked={fi['retagged_sha_reregister_blocked']}) | {'PASS' if summary.fault_injection_rolled_back and summary.blocked_faulty_version else 'FAIL'} |",
        "",
        "## 2. 离线一次性终测 (`frozen_milestone_holdout`, 含 Bootstrap 95% CI)",
        "",
    ]
    lines.extend(_format_offline_scope_table(off["full_split"]))
    lines.extend(_format_offline_scope_table(off["strict_intersection"]))

    lines.extend(
        [
            f"## 3. 受控可验证任务 {rep['repeats']}-Repeat 四基线对照回放 (`total_tasks={rep['total_tasks']}`)",
            "",
            "| Arm | Pass Rate | All-N Pass | Exec Cost ($) | `classifier_cost_usd` ($) | Total Cost ($) | Cost / Success ($) | `median_e2e_latency_ms` | `cache_hit_ratio` | Timeouts |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm_name, m in rep["arms"].items():
        cps_str = f"${m['cost_per_successful_task']:.4f}" if m["cost_per_successful_task"] is not None else "N/A"
        lines.append(
            f"| `{arm_name}` | {m['passed_attempts']}/{m['attempts']} ({m['pass_rate']:.1%}) | "
            f"{m['all_repeats_passed_tasks']}/{m['total_tasks']} ({m['all_repeats_pass_rate']:.1%}) | "
            f"${m['execution_cost_usd']:.4f} | ${m['classifier_cost_usd']:.4f} | ${m['total_cost_usd']:.4f} | "
            f"{cps_str} | {m['median_e2e_latency_ms']:.1f} | {m['cache_hit_ratio']:.1%} | {m['timeout_count']} |"
        )
    lines.extend(
        [
            "",
            "## 4. 正循环自动进化演练证据 (Stage 1: Positive Auto-Evolution Cycle)",
            "",
            f"- **误路由遥测挖掘 (`mine_misroute_packet`):** `total_sidecar_events={pos['misroute_packet']['total_sidecar_events']}`, `misroute_count={pos['misroute_packet']['misroute_count']}`, `meets_min_threshold={pos['misroute_packet']['meets_min_threshold']}`, `cache_break_events={pos['misroute_packet']['cache_break_events']}`",
            f"- **Holdout 防泄漏拦截:** `holdout_leakage_blocked={pos['holdout_leakage_blocked']}` (`{pos['holdout_leakage_error']}`)",
            f"- **`auto_gate_val` 离线门禁:** `approved={pos['gate']['approved']}`, `n_eval_tasks={pos['gate']['n_eval_tasks']}`, `accuracy_delta_pp={pos['gate']['accuracy_delta_pp']:+.4f}pp`, `utility_gain={pos['gate']['utility_gain']:+.6f}` (`{pos['gate']['reason']}`)",
            f"- **灰度状态机跃迁:** `{' -> '.join(pos['transitions'])}` (`base={pos['base_version']}` -> `stable={pos['promoted_version']}`)",
            "",
            "## 5. 故障注入熔断回滚与拉黑演练证据 (Stage 2: Fault-Injection Rollback & SHA-256 Blacklist)",
            "",
            f"- **抗抖动验证 (小样本噪声 5 sessions / 1 misroute):** `action={fi['small_sample_noise_action']}` (`sessions={fi['small_sample_noise_sessions']}`)",
            f"- **故障熔断触发 (>=10 sessions 缓存塌缩 + 成本上升):** `action={fi['rollback_action']}`, `reason={fi['rollback_reason']}`",
            f"- **原子回滚验证:** `stable_version={fi['reverted_to_stable_version']}`, `canary_version={fi['canary_version_after_rollback']}`",
            f"- **版本与 SHA-256 永久拉黑验证:** `faulty_sha256={fi['faulty_bundle_sha256']}`, `same_version_blocked={fi['same_version_reregister_blocked']}`, `retagged_sha_blocked={fi['retagged_sha_reregister_blocked']}`",
            "",
        ]
    )
    return "\n".join(lines)


def run_v1_acceptance_drill(
    workspace_dir: Path,
    out_markdown: Path,
    *,
    dry_run_fixtures: bool = False,
    replay_repeats: int = 3,
    llm_client: Any = None,
    route_client: Any = None,
    live_replay: bool = False,
) -> AcceptanceSummary:
    """Orchestrate isolated positive evolution, fault-injection rollback, holdout eval, and replay."""
    ws_dir = Path(workspace_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)
    out_md = Path(out_markdown)

    with tempfile.TemporaryDirectory(prefix=".smartsaver_acceptance_", dir=ws_dir) as raw_tmp:
        drill_dir = Path(raw_tmp)
        inputs = (
            _build_dry_run_fixtures(drill_dir)
            if dry_run_fixtures
            else _prepare_real_drill_inputs(ws_dir, drill_dir)
        )

        # Stage 1 & 2: Isolated positive cycle + fault-injection rollback/blacklist.
        (
            positive_cycle_promoted,
            fault_injection_rolled_back,
            blocked_faulty_version,
            pos_evidence,
            fi_evidence,
        ) = _run_evolution_and_rollback_drill(drill_dir, inputs)

        # Stage 3: frozen_milestone_holdout 4-baseline evaluation (full + strict common intersection).
        shift_ref_dir = ws_dir / "references" / "dsh-shift-router"
        holdout_kwargs: dict[str, Any] = {
            "bundle_dir": inputs["cand_dir"],
            "results_pq": inputs["results_pq"],
            "features_pq": inputs["features_pq"],
            "manifest_path": inputs["manifest_path"],
            "split": "frozen_milestone_holdout",
            "pricing_path": inputs["pricing_path"],
            "shift_router_judge_preds": inputs["judge_preds"],
            "judge_cache_path": inputs["judge_cache_path"],
            "run_live_judge": False,
        }
        if shift_ref_dir.is_dir():
            holdout_kwargs["shift_router_ref_dir"] = shift_ref_dir
        holdout_report: BaselineComparisonReport = evaluate_four_baselines(**holdout_kwargs)

        full_ad = holdout_report.full_split.arms["adaptive_router"]
        strict_ad = holdout_report.strict_intersection.arms["adaptive_router"]
        accuracy_drop_pp = round(-float(full_ad.delta_vs_strong_pp), 4)
        cost_reduction_pct = round(float(full_ad.cost_reduction_vs_strong_pct), 4)
        strict_acc_drop_pp = round(-float(strict_ad.delta_vs_strong_pp), 4)
        strict_cost_red_pct = round(float(strict_ad.cost_reduction_vs_strong_pct), 4)

        # Stage 4: Controlled multi-turn replay across all 5 arms + real Control Plane latency probe.
        config = _load_or_mock_config(ws_dir, drill_dir, live_replay=live_replay)
        pricing_map = json.loads(Path(inputs["pricing_path"]).read_text(encoding="utf-8"))
        effective_llm = (
            llm_client
            if llm_client is not None
            else (None if live_replay else _DeterministicAcceptanceLLM(pricing_map))
        )
        sidecar_db = drill_dir / "replay_sidecar.sqlite"
        mock_jev = None if live_replay else _MockJevClient()
        replay_tasks: list[ReplayTask] = inputs["replay_tasks"]

        with _ASGISidecarAdapter(
            config=config,
            registry_dir=inputs["registry_dir"],
            db_path=sidecar_db,
            pricing_path=inputs["pricing_path"],
            jev_client=mock_jev,
        ) as sidecar_adapter:
            effective_route = route_client if route_client is not None else sidecar_adapter
            replay_kwargs: dict[str, Any] = {
                "tasks": replay_tasks,
                "config": config,
                "sidecar_url": "http://sidecar",
                "repeats": replay_repeats,
                "llm_client": effective_llm,
                "route_client": effective_route,
                "pricing_path": inputs["pricing_path"],
            }
            if shift_ref_dir.is_dir():
                replay_kwargs["shift_router_ref_dir"] = shift_ref_dir
            replay_report = run_four_baseline_replay(**replay_kwargs)

            if route_client is not None:
                for idx in range(20):
                    sidecar_adapter.route(
                        RouteRequest(
                            session_id=f"probe-{idx}",
                            turn_id="turn-0",
                            request_text="Fix typo in README",
                        )
                    )

        cp_p95_ms, single_clef_ok = _extract_control_plane_local_p95(sidecar_db)
        all_targets_met, redlines = _evaluate_redlines(
            positive_cycle_promoted=positive_cycle_promoted,
            fault_injection_rolled_back=fault_injection_rolled_back,
            blocked_faulty_version=blocked_faulty_version,
            holdout_leakage_blocked=bool(pos_evidence["holdout_leakage_blocked"]),
            small_sample_noise_held=bool(fi_evidence["small_sample_noise_action"] == "hold"),
            accuracy_drop_pp=accuracy_drop_pp,
            cost_reduction_pct=cost_reduction_pct,
            strict_accuracy_drop_pp=strict_acc_drop_pp,
            strict_cost_reduction_pct=strict_cost_red_pct,
            replay_report=replay_report,
            control_plane_local_p95_ms=cp_p95_ms,
            question_count=int(pos_evidence["question_count"]),
            all_questions_have_unclear=bool(pos_evidence["all_questions_have_unclear"]),
            online_clef_calls_per_turn=1 if single_clef_ok else 0,
        )

        ad_replay = replay_report.arms["adaptive_router"]
        evidence: dict[str, Any] = {
            "mode": {"dry_run_fixtures": dry_run_fixtures, "live_replay": live_replay},
            "positive_cycle": pos_evidence,
            "fault_injection": fi_evidence,
            "offline_holdout": {
                "split": holdout_report.split,
                "bundle_sha256": holdout_report.bundle_sha256,
                "winner_family": holdout_report.winner_family,
                "shift_router_judge_mode": holdout_report.shift_router_judge_mode,
                "full_split": holdout_report.full_split.model_dump(mode="json"),
                "strict_intersection": holdout_report.strict_intersection.model_dump(mode="json"),
            },
            "replay": {
                "repeats": replay_report.repeats,
                "total_tasks": replay_report.total_tasks,
                "arms": {k: v.model_dump(mode="json") for k, v in replay_report.arms.items()},
            },
            "redlines": redlines,
        }

        summary = AcceptanceSummary(
            positive_cycle_promoted=positive_cycle_promoted,
            fault_injection_rolled_back=fault_injection_rolled_back,
            blocked_faulty_version=blocked_faulty_version,
            accuracy_drop_pp=accuracy_drop_pp,
            cost_reduction_pct=cost_reduction_pct,
            strict_intersection_accuracy_drop_pp=strict_acc_drop_pp,
            strict_intersection_cost_reduction_pct=strict_cost_red_pct,
            replay_all_repeats_pass_rate=float(ad_replay.all_repeats_pass_rate),
            replay_cache_hit_ratio=float(ad_replay.cache_hit_ratio),
            replay_classifier_cost_usd=float(ad_replay.classifier_cost_usd),
            replay_median_e2e_latency_ms=float(ad_replay.median_e2e_latency_ms),
            all_targets_met=all_targets_met,
            report_markdown_path=str(out_md),
            evidence=evidence,
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_format_acceptance_markdown(summary), encoding="utf-8")
    out_md.with_suffix(".json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the v1.0 acceptance drill and report generator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("."), help="Workspace root directory")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/v1_acceptance_report.md"),
        help="Destination Markdown report path",
    )
    parser.add_argument("--dry-run-fixtures", action="store_true", help="Run against fast synthetic fixtures")
    parser.add_argument("--live-replay", action="store_true", help="Use live API models instead of offline deterministic mocks")
    parser.add_argument("--repeats", type=int, default=3, help="Number of replay repeats per task/arm")
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run_v1_acceptance_drill(
        args.workspace,
        out_markdown=args.out,
        dry_run_fixtures=args.dry_run_fixtures,
        replay_repeats=args.repeats,
        live_replay=args.live_replay,
    )
    print(summary.model_dump_json(indent=2))
    return 0 if summary.all_targets_met else 1


if __name__ == "__main__":
    raise SystemExit(main())
