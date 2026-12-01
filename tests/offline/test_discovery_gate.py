from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from control_plane.config_loader.loader import DecisionModelConfig, ExecutionAction, LoadedConfig
from control_plane.jev_client.client import JevDecisionClient, QuestionSpec
from offline.discovery.packet import build_discovery_diff_packet, main as packet_main
from offline.discovery.reliability_gate import (
    ReliabilityReport,
    TeacherRefusalError,
    _classify_task_with_clef,
    _classify_task_with_teacher,
    evaluate_label_reliability,
    main as gate_main,
    run_live_reliability_gate,
    sample_discovery_tasks,
)
from offline.discovery.validator import validate_candidate_questions
from offline.ingest.pipeline import build_unified_dataset
from offline.ingest.schema import NormalizedBenchmarkRecord, write_normalized_jsonl


def _valid_candidates(n: int = 30, *, prefix: str = "q") -> list[dict[str, object]]:
    return [
        {
            "id": f"{prefix}{i}",
            "prompt": f"Does task require capability dimension {i}?",
            "options": ["yes", "no", "unclear"],
        }
        for i in range(n)
    ]


def _build_synthetic_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Create a multi-split parquet + manifest with discovery diff patterns and missing cells."""
    norm_dir = tmp_path / "normalized"
    records: list[NormalizedBenchmarkRecord] = []

    # 8 groups across 4 sources so all 4 splits are populated cleanly.
    # Include a MaxxBench group with 2 tasks to test variant-pair handling.
    groups = [
        ("terminal-bench-4.1", "terminal-bench-4.1:g1", ["tb-1"]),
        ("terminal-bench-4.1", "terminal-bench-4.1:g2", ["tb-2"]),
        ("maxxbench", "maxxbench:org/repo-pair", ["mx-pair-1", "mx-pair-2"]),
        ("maxxbench", "maxxbench:org/repo-solo", ["mx-solo"]),
        ("search-swe", "search-swe:repo1", ["swe-1"]),
        ("search-swe", "search-swe:repo2", ["swe-2"]),
        ("terminal-tasks-open", "terminal-tasks-open:sci1", ["tto-1"]),
        ("terminal-tasks-open", "terminal-tasks-open:sci2", ["tto-2"]),
    ]
    for source, gkey, tids in groups:
        for tid in tids:
            long_text = (
                f"Task {tid} description. " + ("detailed specification " * 180)
                if tid == "mx-pair-1"
                else f"Task {tid} description for benchmark {source}."
            )
            # Flash
            flash_pass = tid in {"tb-2", "mx-pair-2", "swe-2", "tto-2"}
            records.append(
                NormalizedBenchmarkRecord(
                    task_id=tid,
                    source_benchmark=source,
                    group_key=gkey,
                    task_text=long_text,
                    raw_model_id="raw_ds",
                    harness="cli",
                    trial_id="tr1",
                    passed=flash_pass,
                    failure_type="value_correct" if flash_pass else "other",
                    cost_usd=None if tid == "mx-pair-1" else 0.01,
                )
            )
            # Opus
            opus_pass = tid not in {"tb-2", "tto-2"}
            records.append(
                NormalizedBenchmarkRecord(
                    task_id=tid,
                    source_benchmark=source,
                    group_key=gkey,
                    task_text=long_text,
                    raw_model_id="raw_opus",
                    harness="cli",
                    thinking="max",
                    trial_id="tr1",
                    passed=opus_pass,
                    failure_type="value_correct" if opus_pass else "timeout",
                    cost_usd=0.25,
                )
            )
            # GPT-6.2-sol omitted on maxxbench to test missing -> None (never 0)
            if source != "maxxbench":
                sol_pass = tid not in {"mx-solo", "swe-1", "tto-2"}
                records.append(
                    NormalizedBenchmarkRecord(
                        task_id=tid,
                        source_benchmark=source,
                        group_key=gkey,
                        task_text=long_text,
                        raw_model_id="raw_sol",
                        harness="cli",
                        trial_id="tr1",
                        passed=sol_pass,
                        failure_type="value_correct" if sol_pass else "format_error",
                        cost_usd=0.18,
                    )
                )

    for src in ("terminal-bench-4.1", "maxxbench", "search-swe", "terminal-tasks-open"):
        write_normalized_jsonl(
            [r for r in records if r.source_benchmark == src],
            norm_dir / f"{src}.jsonl",
        )

    pricing = tmp_path / "pricing.json"
    pricing.write_text(
        json.dumps(
            {
                "deepseek-flash": {"in": 0.15, "cached_in": 0.003, "out": 0.6},
                "claude-opus-5-5": {"in": 5.0, "cached_in": 0.5, "out": 25.0},
                "gpt-6.2-sol": {"in": 2.0, "cached_in": 0.2, "out": 8.0},
            }
        ),
        encoding="utf-8",
    )
    mapping = tmp_path / "mapping.json"
    mapping.write_text(
        json.dumps(
            {
                "raw_ds": {"canonical_model_id": "deepseek-flash", "thinking": None},
                "raw_opus": {"canonical_model_id": "claude-opus-5-5", "thinking": "max"},
                "raw_sol": {"canonical_model_id": "gpt-6.2-sol", "thinking": None},
            }
        ),
        encoding="utf-8",
    )

    out_pq = tmp_path / "benchmark_results.parquet"
    out_mf = tmp_path / "dataset_split_manifest.json"
    build_unified_dataset(norm_dir, pricing, mapping, out_pq, out_mf, seed=42)
    return out_pq, out_mf


# ---------------------------------------------------------------------------
# Label Reliability Gate unit tests
# ---------------------------------------------------------------------------


def test_reliability_gate_filters_ambiguous_and_unreproducible_questions():
    # q_good: 100% teacher agreement, 90% Clef match -> PASS
    # q_ambig: 60% teacher agreement -> REJECT
    # q_hard_for_clef: 100% teacher agreement, 50% Clef match -> REJECT
    ta = {f"t{i}": {"q_good": "yes", "q_ambig": "yes", "q_hard_for_clef": "yes"} for i in range(10)}
    tb = {f"t{i}": {"q_good": "yes", "q_ambig": "yes" if i < 6 else "no", "q_hard_for_clef": "yes"} for i in range(10)}
    cl = {f"t{i}": {"q_good": "yes" if i < 9 else "no", "q_ambig": "yes", "q_hard_for_clef": "yes" if i < 5 else "no"} for i in range(10)}
    rep = evaluate_label_reliability(ta, tb, cl, min_teacher_agree=0.85, min_clef_match=0.80)
    assert isinstance(rep, ReliabilityReport)
    assert rep.passed_question_ids == ["q_good"]
    assert set(rep.rejected_reasons.keys()) == {"q_ambig", "q_hard_for_clef"}
    assert rep.per_question_metrics["q_good"].teacher_agreement == pytest.approx(1.0)
    assert rep.per_question_metrics["q_good"].clef_match_on_agreed == pytest.approx(0.9)
    assert rep.per_question_metrics["q_good"].n_tasks == 10
    assert rep.per_question_metrics["q_good"].n_agreed == 10
    assert rep.per_question_metrics["q_good"].passed is True
    assert rep.per_question_metrics["q_ambig"].passed is False


def test_reliability_gate_handles_zero_overlap_zero_agreed_and_boundaries():
    ta = {f"t{i}": {"q_exact_boundary": "yes", "q_zero_agree": "yes", "q_no_clef": "yes"} for i in range(20)}
    tb = {
        f"t{i}": {
            "q_exact_boundary": "yes" if i < 17 else "no",  # 17/20 = 0.85 exact boundary
            "q_zero_agree": "no",  # 0 agreed tasks
            "q_no_clef": "yes",
        }
        for i in range(20)
    }
    # On 17 agreed tasks (t0..t16), Clef matches 14/17 = 0.8235 >= 0.80
    cl = {
        f"t{i}": {
            "q_exact_boundary": "yes" if i < 14 else "no",
            "q_zero_agree": "yes",
        }
        for i in range(20)
    }
    # Add question only in teacher_a -> 0 overlapping teacher tasks
    ta["t0"]["q_no_overlap"] = "yes"
    cl["t0"]["q_no_overlap"] = "yes"

    rep = evaluate_label_reliability(ta, tb, cl, min_teacher_agree=0.85, min_clef_match=0.80)
    assert rep.passed_question_ids == ["q_exact_boundary"]
    assert "q_zero_agree" in rep.rejected_reasons
    assert "q_no_clef" in rep.rejected_reasons
    assert "q_no_overlap" in rep.rejected_reasons
    assert rep.per_question_metrics["q_no_overlap"].n_tasks == 0
    assert rep.per_question_metrics["q_no_overlap"].teacher_agreement == 0.0
    assert rep.per_question_metrics["q_zero_agree"].n_agreed == 0
    assert rep.per_question_metrics["q_zero_agree"].clef_match_on_agreed == 0.0
    assert rep.per_question_metrics["q_no_clef"].clef_match_on_agreed == 0.0


# ---------------------------------------------------------------------------
# Candidate Question Validator unit tests
# ---------------------------------------------------------------------------


def test_validator_rejects_question_without_unclear_option(tmp_path: Path):
    p = tmp_path / "cand.json"
    p.write_text(
        json.dumps([{"id": f"q{i}", "prompt": f"Prompt {i}?", "options": ["yes", "no"]} for i in range(30)]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unclear"):
        validate_candidate_questions(p)


def test_validator_checks_bounds_uniqueness_and_near_duplicates(tmp_path: Path):
    # Too few (<30)
    p_few = tmp_path / "few.json"
    p_few.write_text(json.dumps(_valid_candidates(29)), encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        validate_candidate_questions(p_few)

    # Too many (>60)
    p_many = tmp_path / "many.json"
    p_many.write_text(json.dumps(_valid_candidates(61)), encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        validate_candidate_questions(p_many)

    # Duplicate IDs
    dup_id = _valid_candidates(30)
    dup_id[5]["id"] = dup_id[0]["id"]
    p_dup_id = tmp_path / "dup_id.json"
    p_dup_id.write_text(json.dumps(dup_id), encoding="utf-8")
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        validate_candidate_questions(p_dup_id)

    # Near-duplicate prompts (differ only by punctuation/articles)
    near_dup = _valid_candidates(30)
    near_dup[0]["prompt"] = "Does the task require cross-file symbol resolution?"
    near_dup[1]["prompt"] = "Does this task require cross file symbol resolution"
    p_near = tmp_path / "near.json"
    p_near.write_text(json.dumps(near_dup), encoding="utf-8")
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        validate_candidate_questions(p_near)

    # Dict wrapper {"questions": [...]} valid 30 distinct items passes
    p_ok = tmp_path / "ok.json"
    p_ok.write_text(json.dumps({"questions": _valid_candidates(30)}), encoding="utf-8")
    validated = validate_candidate_questions(p_ok)
    assert len(validated) == 30
    assert all(isinstance(q, QuestionSpec) for q in validated)


# ---------------------------------------------------------------------------
# Discovery diff packet builder tests
# ---------------------------------------------------------------------------


def test_build_discovery_diff_packet_enforces_no_leakage_and_ranks_diffs(tmp_path: Path):
    pq, mf = _build_synthetic_dataset(tmp_path)
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    expected_disc = set(manifest["splits"]["discovery"])
    assert expected_disc

    out_pkt = tmp_path / "diff_packet.json"
    count = build_discovery_diff_packet(
        parquet_path=pq,
        manifest_path=mf,
        flash_model="deepseek-flash",
        strong_models=["claude-opus-5-5", "gpt-6.2-sol"],
        out_packet=out_pkt,
        max_task_chars=300,
    )
    assert count == len(expected_disc)
    pkt = json.loads(out_pkt.read_text(encoding="utf-8"))
    assert pkt["allowed_splits"] == ["discovery"]
    assert pkt["task_count"] == len(expected_disc)
    returned_ids = {t["task_id"] for t in pkt["tasks"]}
    assert returned_ids == expected_disc

    # Check None preservation (missing gpt-6.2-sol on maxxbench, missing cost_usd on mx-pair-1)
    for task in pkt["tasks"]:
        if task["source_benchmark"] == "maxxbench":
            assert task["models"]["gpt-6.2-sol"]["pass_rate"] is None
            assert task["models"]["gpt-6.2-sol"]["failure_type"] is None
            assert task["models"]["gpt-6.2-sol"]["cost_usd"] is None
        if task["task_id"] == "mx-pair-1":
            assert task["models"]["deepseek-flash"]["cost_usd"] is None
            assert task["task_text_truncated"] is True
            assert len(task["task_text"]) <= 340

    # Ranking check: tasks where Flash failed and strong succeeded must rank ahead of tasks where Flash passed
    priorities = [t["priority_score"] for t in pkt["tasks"]]
    assert priorities == sorted(priorities, reverse=True)

    # Leakage test: tamper parquet so a frozen_milestone_holdout task pretends split='discovery'
    holdout_tid = manifest["splits"]["frozen_milestone_holdout"][0]
    df = pd.read_parquet(pq)
    df.loc[df["task_id"] == holdout_tid, "split"] = "discovery"
    tampered_pq = tmp_path / "tampered.parquet"
    df.to_parquet(tampered_pq, index=False)

    with pytest.raises(ValueError, match="Split leakage"):
        build_discovery_diff_packet(
            parquet_path=tampered_pq,
            manifest_path=mf,
            flash_model="deepseek-flash",
            strong_models=["claude-opus-5-5", "gpt-6.2-sol"],
            out_packet=tmp_path / "leaked.json",
        )


def test_packet_cli_runs_end_to_end(tmp_path: Path):
    pq, mf = _build_synthetic_dataset(tmp_path)
    out_pkt = tmp_path / "cli_pkt.json"
    rc = packet_main(
        [
            "--parquet",
            str(pq),
            "--manifest",
            str(mf),
            "--out",
            str(out_pkt),
            "--flash-model",
            "deepseek-flash",
            "--strong-models",
            "claude-opus-5-5,gpt-6.2-sol",
        ]
    )
    assert rc == 0
    pkt = json.loads(out_pkt.read_text(encoding="utf-8"))
    assert pkt["task_count"] >= 1


# ---------------------------------------------------------------------------
# Reliability Gate CLI offline mode & mocked live mode tests
# ---------------------------------------------------------------------------


def test_reliability_gate_cli_offline_mode(tmp_path: Path):
    cands = _valid_candidates(30)
    cand_path = tmp_path / "raw_candidates.json"
    cand_path.write_text(json.dumps(cands), encoding="utf-8")

    # First 5 questions pass; remaining 25 fail teacher agreement
    ta = {f"t{i}": {f"q{j}": "yes" for j in range(30)} for i in range(10)}
    tb = {
        f"t{i}": {
            f"q{j}": ("yes" if (j < 5 or i < 4) else "no")
            for j in range(30)
        }
        for i in range(10)
    }
    cl = {
        f"t{i}": {
            f"q{j}": ("yes" if (j < 4 or (j == 4 and i < 9)) else "no")
            for j in range(30)
        }
        for i in range(10)
    }
    ta_p, tb_p, cl_p = tmp_path / "ta.json", tmp_path / "tb.json", tmp_path / "cl.json"
    ta_p.write_text(json.dumps(ta), encoding="utf-8")
    tb_p.write_text(json.dumps(tb), encoding="utf-8")
    cl_p.write_text(json.dumps(cl), encoding="utf-8")

    out_p = tmp_path / "candidate_questions.json"
    rep_p = tmp_path / "reliability_report.json"

    rc = gate_main(
        [
            "--candidates",
            str(cand_path),
            "--out",
            str(out_p),
            "--report-out",
            str(rep_p),
            "--teacher-a",
            str(ta_p),
            "--teacher-b",
            str(tb_p),
            "--clef",
            str(cl_p),
        ]
    )
    assert rc == 0

    passed = json.loads(out_p.read_text(encoding="utf-8"))
    assert [q["id"] for q in passed] == [f"q{j}" for j in range(5)]
    report = json.loads(rep_p.read_text(encoding="utf-8"))
    assert report["passed_count"] == 5
    assert report["rejected_count"] == 25
    assert report["passed_question_ids"] == [f"q{j}" for j in range(5)]


def test_sample_discovery_tasks_and_live_gate_chunked_with_mocks(tmp_path: Path):
    pq, mf = _build_synthetic_dataset(tmp_path)
    sampled = sample_discovery_tasks(pq, mf, sample_size=2, seed=42)
    assert len(sampled) == 2
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    disc_set = set(manifest["splits"]["discovery"])
    assert all(row["task_id"] in disc_set for row in sampled)

    # Mock live HTTP calls for Anthropic, OpenAI, and Cloudflare Clef (chunk_size=9 on 30 questions -> 4 chunks)
    cands_raw = _valid_candidates(30)
    cands_path = tmp_path / "raw_candidates.json"
    cands_path.write_text(json.dumps(cands_raw), encoding="utf-8")

    clef_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal clef_calls
        url = str(req.url)
        body = json.loads(req.content.decode("utf-8"))
        if url.endswith("/v1/messages"):
            assert req.headers.get("x-api-key") == "secret-claude"
            answers = {f"q{i}": "yes" for i in range(30)}
            return httpx.Response(200, json={"content": [{"type": "text", "text": json.dumps({"answers": answers})}]})
        if url.endswith("/v1/chat/completions"):
            assert req.headers.get("authorization") == "Bearer secret-gpt"
            answers = {f"q{i}": ("yes" if i < 10 else "no") for i in range(30)}
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps({"answers": answers})}}]},
            )
        if "@cf/cloudflare/clef" in url:
            clef_calls += 1
            qids = list(body["questions"].keys())
            assert len(qids) <= 9
            # Make q0..q4 match 'yes', q5..q9 disagree ('no')
            answers = {}
            for qid in qids:
                idx = int(qid[1:])
                if idx < 5:
                    probs = {"yes": 0.85, "no": 0.10, "unclear": 0.05}
                else:
                    probs = {"yes": 0.10, "no": 0.85, "unclear": 0.05}
                answers[qid] = {"type": "choice", "choice": "yes" if idx < 5 else "no", "probabilities": probs}
            return httpx.Response(200, json={"success": True, "result": {"model": "clef", "answers": answers}})
        raise AssertionError(f"Unexpected URL: {url}")

    loaded_cfg = LoadedConfig(
        decision_model=DecisionModelConfig(
            model_id="clef",
            base_url="https://cf.example/ai/run/",
            auth_token="secret-cf",
            llm_type="openai_response",
        ),
        execution_actions=[
            ExecutionAction(
                model_id="deepseek-flash",
                thinking=None,
                base_url="https://api.deepseek.com/",
                auth_token="secret-ds",
                llm_type="openai_completion",
                max_output_tokens=393216,
                model_family="deepseek",
                endpoint_family="api.deepseek.com:openai_completion",
            ),
            ExecutionAction(
                model_id="claude-opus-5-5",
                thinking="none",
                base_url="https://sudocode.run",
                auth_token="secret-claude",
                llm_type="anthropic_message",
                max_output_tokens=None,
                model_family="claude",
                endpoint_family="sudocode.run:anthropic_message",
            ),
            ExecutionAction(
                model_id="gpt-6.2-sol",
                thinking=None,
                base_url="https://sudocode.run",
                auth_token="secret-gpt",
                llm_type="openai_completion",
                max_output_tokens=None,
                model_family="gpt",
                endpoint_family="sudocode.run:openai_completion",
            ),
        ],
        flash_anchor=ExecutionAction(
            model_id="deepseek-flash",
            thinking=None,
            base_url="https://api.deepseek.com/",
            auth_token="secret-ds",
            llm_type="openai_completion",
            max_output_tokens=393216,
            model_family="deepseek",
            endpoint_family="api.deepseek.com:openai_completion",
        ),
        strong_anchor=ExecutionAction(
            model_id="claude-opus-5-5",
            thinking="none",
            base_url="https://sudocode.run",
            auth_token="secret-claude",
            llm_type="anthropic_message",
            max_output_tokens=None,
            model_family="claude",
            endpoint_family="sudocode.run:anthropic_message",
        ),
        raw_entries_count=4,
    )

    transport = httpx.MockTransport(handler)
    report, passed_qs = asyncio.run(
        run_live_reliability_gate(
            candidates=validate_candidate_questions(cands_path),
            sampled_tasks=sampled,
            loaded_config=loaded_cfg,
            min_teacher_agree=0.85,
            min_clef_match=0.80,
            timeout_sec=15.0,
            clef_chunk_size=9,
            transport=transport,
        )
    )
    assert [q.id for q in passed_qs] == [f"q{i}" for i in range(5)]
    assert report.passed_question_ids == [f"q{i}" for i in range(5)]
    # 2 tasks * ceil(30 / 9) = 2 * 4 = 8 Clef calls
    assert clef_calls == 8


def test_teacher_chunking_max_tokens_and_safe_diagnostics(tmp_path: Path):
    """Verify teacher_chunk_size splits 45 questions into 3 chunks with max_tokens=8192."""
    questions = [
        QuestionSpec(id=f"q{i}", prompt=f"Capability {i}?", options=["yes", "no", "unclear"])
        for i in range(45)
    ]
    seen_chunks: dict[str, list[list[str]]] = {"claude": [], "gpt": []}
    seen_max_tokens: dict[str, list[int]] = {"claude": [], "gpt": []}

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        body = json.loads(req.content.decode("utf-8"))
        # Extract embedded JSON payload from user prompt to inspect chunked questions
        user_content = body["messages"][-1]["content"]
        payload = json.loads(user_content.split("\n\n", 1)[1])
        chunk_qids = [item["id"] for item in payload["questions"]]
        assert 1 <= len(chunk_qids) <= 15

        if url.endswith("/v1/messages"):
            seen_chunks["claude"].append(chunk_qids)
            seen_max_tokens["claude"].append(body["max_tokens"])
            answers = {qid: "yes" for qid in chunk_qids}
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "reasoning trace..."},
                        {"type": "text", "text": json.dumps({"answers": answers})},
                    ]
                },
            )
        if url.endswith("/v1/chat/completions"):
            seen_chunks["gpt"].append(chunk_qids)
            seen_max_tokens["gpt"].append(body["max_tokens"])
            answers = {qid: "yes" for qid in chunk_qids}
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps({"answers": answers})}}]},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    claude_action = ExecutionAction(
        model_id="claude-opus-5-5",
        thinking="none",
        base_url="https://sudocode.run",
        auth_token="sk-ant-secret-token-1234567890",
        llm_type="anthropic_message",
        max_output_tokens=None,
        model_family="claude",
        endpoint_family="sudocode.run:anthropic_message",
    )
    gpt_action = ExecutionAction(
        model_id="gpt-6.2-sol",
        thinking=None,
        base_url="https://sudocode.run",
        auth_token="sk-proj-secret-token-1234567890",
        llm_type="openai_completion",
        max_output_tokens=None,
        model_family="gpt",
        endpoint_family="sudocode.run:openai_completion",
    )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            res_c = await _classify_task_with_teacher(
                client,
                claude_action,
                "Inspect multi-chunk classification.",
                questions,
                teacher_chunk_size=15,
            )
            res_g = await _classify_task_with_teacher(
                client,
                gpt_action,
                "Inspect multi-chunk classification.",
                questions,
                teacher_chunk_size=15,
            )
            return res_c, res_g

    res_c, res_g = asyncio.run(_run())
    assert len(seen_chunks["claude"]) == 3
    assert len(seen_chunks["gpt"]) == 3
    assert all(mt == 8192 for mt in seen_max_tokens["claude"])
    assert all(mt == 8192 for mt in seen_max_tokens["gpt"])
    assert set(res_c.keys()) == {f"q{i}" for i in range(45)}
    assert set(res_g.keys()) == {f"q{i}" for i in range(45)}

    # Also verify failed attempts include safe diagnostic detail without leaking secrets or URLs
    def failing_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "stop_reason": "max_tokens",
                "content": [
                    {"type": "thinking", "thinking": "long reasoning"},
                    {
                        "type": "text",
                        "text": '{"answers": {"q0": "yes"  # truncated sk-ant-secret-token-1234567890 https://sudocode.run/secret',
                    },
                ],
            },
        )

    async def _run_fail():
        async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as client:
            await _classify_task_with_teacher(
                client,
                claude_action,
                "Fail with truncated output.",
                questions[:15],
                teacher_chunk_size=15,
                max_attempts=1,
            )

    with pytest.raises(RuntimeError) as exc_info:
        asyncio.run(_run_fail())
    msg = str(exc_info.value)
    assert "max_tokens" in msg or "ValueError" in msg
    assert "sk-ant-secret" not in msg
    assert "https://sudocode.run" not in msg


def test_clef_recovers_from_transient_httpx_error_across_chunks():
    """Verify _classify_task_with_clef retries transient httpx.HTTPError across multi-chunk batches."""
    questions = [
        QuestionSpec(id=f"q{i}", prompt=f"Clef Q{i}?", options=["yes", "no", "unclear"])
        for i in range(12)
    ]
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise httpx.RemoteProtocolError("transient stream reset", request=req)
        body = json.loads(req.content.decode("utf-8"))
        qids = list(body["questions"].keys())
        answers = {
            qid: {
                "type": "choice",
                "choice": "yes",
                "probabilities": {"yes": 0.85, "no": 0.10, "unclear": 0.05},
            }
            for qid in qids
        }
        return httpx.Response(200, json={"success": True, "result": {"model": "clef", "answers": answers}})

    cfg = DecisionModelConfig(
        model_id="clef",
        base_url="https://cf.example/ai/run/",
        auth_token="secret-cf",
        llm_type="openai_response",
    )

    async def _run():
        async with JevDecisionClient(
            cfg,
            timeout_sec=15.0,
            transport=httpx.MockTransport(handler),
        ) as jev_client:
            return await _classify_task_with_clef(
                jev_client,
                "Task text for transient recovery.",
                questions,
                clef_chunk_size=9,
                max_attempts=3,
            )

    labels = asyncio.run(_run())
    # Chunk 1 (9 qs) succeeds on call 1; Chunk 2 (3 qs) hits RemoteProtocolError on call 2, recovers on call 3
    assert calls == 3
    assert labels == {f"q{i}": "yes" for i in range(12)}

    # Also test direct httpx.HTTPError raised by a client before MalformedDecisionError wrapping
    class _StubClefClient:
        def __init__(self) -> None:
            self.calls = 0

        async def classify_once(self, packet_text: str, chunk: list[QuestionSpec], *, allow_candidate_batch: bool = False):
            self.calls += 1
            if self.calls == 1:
                raise httpx.ReadTimeout("transient read timeout")
            from control_plane.jev_client.client import DecisionResult
            return DecisionResult(
                probabilities={q.id: {"yes": 0.9, "no": 0.05, "unclear": 0.05} for q in chunk},
                latency_ms=10.0,
                classifier_cost_usd=0.0,
                raw_question_count=len(chunk),
            )

    stub = _StubClefClient()
    stub_labels = asyncio.run(
        _classify_task_with_clef(
            stub,  # type: ignore[arg-type]
            "Task text for direct httpx retry.",
            questions,
            clef_chunk_size=9,
            max_attempts=3,
        )
    )
    assert stub.calls == 3  # 1 failure + 2 successful chunks
    assert stub_labels == {f"q{i}": "yes" for i in range(12)}


def test_teacher_refusal_skips_task_without_retry_and_records_skipped(tmp_path: Path):
    """Verify stop_reason=refusal / finish_reason=content_filter skips task without retrying."""
    questions = [
        QuestionSpec(id=f"q{i}", prompt=f"Refusal Q{i}?", options=["yes", "no", "unclear"])
        for i in range(30)
    ]
    refusal_calls = 0

    def refusal_handler(req: httpx.Request) -> httpx.Response:
        nonlocal refusal_calls
        refusal_calls += 1
        url = str(req.url)
        body = json.loads(req.content.decode("utf-8"))
        if "@cf/cloudflare/clef" in url:
            answers = {
                qid: {
                    "type": "choice",
                    "choice": "yes",
                    "probabilities": {"yes": 0.9, "no": 0.05, "unclear": 0.05},
                }
                for qid in body["questions"]
            }
            return httpx.Response(200, json={"success": True, "result": {"model": "clef", "answers": answers}})

        user_content = body["messages"][-1]["content"]
        payload = json.loads(user_content.split("\n\n", 1)[1])
        chunk_qids = [item["id"] for item in payload["questions"]]

        if url.endswith("/v1/messages"):
            if "constrained-molecular-search" in payload["task_description"]:
                return httpx.Response(
                    200,
                    json={"stop_reason": "refusal", "content": []},
                )
            answers = {qid: "yes" for qid in chunk_qids}
            return httpx.Response(
                200,
                json={"content": [{"type": "text", "text": json.dumps({"answers": answers})}]},
            )
        if url.endswith("/v1/chat/completions"):
            if "content-filter-trigger" in payload["task_description"]:
                return httpx.Response(
                    200,
                    json={"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]},
                )
            answers = {qid: "yes" for qid in chunk_qids}
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps({"answers": answers})}}]},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    loaded_cfg = LoadedConfig(
        decision_model=DecisionModelConfig(
            model_id="clef",
            base_url="https://cf.example/ai/run/",
            auth_token="secret-cf",
            llm_type="openai_response",
        ),
        execution_actions=[
            ExecutionAction(
                model_id="deepseek-flash",
                thinking=None,
                base_url="https://api.deepseek.com/",
                auth_token="secret-ds",
                llm_type="openai_completion",
                max_output_tokens=393216,
                model_family="deepseek",
                endpoint_family="api.deepseek.com:openai_completion",
            ),
            ExecutionAction(
                model_id="claude-opus-5-5",
                thinking="none",
                base_url="https://sudocode.run",
                auth_token="secret-claude",
                llm_type="anthropic_message",
                max_output_tokens=None,
                model_family="claude",
                endpoint_family="sudocode.run:anthropic_message",
            ),
            ExecutionAction(
                model_id="gpt-6.2-sol",
                thinking=None,
                base_url="https://sudocode.run",
                auth_token="secret-gpt",
                llm_type="openai_completion",
                max_output_tokens=None,
                model_family="gpt",
                endpoint_family="sudocode.run:openai_completion",
            ),
        ],
        flash_anchor=ExecutionAction(
            model_id="deepseek-flash",
            thinking=None,
            base_url="https://api.deepseek.com/",
            auth_token="secret-ds",
            llm_type="openai_completion",
            max_output_tokens=393216,
            model_family="deepseek",
            endpoint_family="api.deepseek.com:openai_completion",
        ),
        strong_anchor=ExecutionAction(
            model_id="claude-opus-5-5",
            thinking="none",
            base_url="https://sudocode.run",
            auth_token="secret-claude",
            llm_type="anthropic_message",
            max_output_tokens=None,
            model_family="claude",
            endpoint_family="sudocode.run:anthropic_message",
        ),
        raw_entries_count=4,
    )

    # 1. Direct _classify_task_with_teacher raises TeacherRefusalError immediately (1 attempt, not 3)
    async def _check_direct():
        async with httpx.AsyncClient(transport=httpx.MockTransport(refusal_handler)) as hc:
            with pytest.raises(TeacherRefusalError, match="refusal"):
                await _classify_task_with_teacher(
                    hc,
                    loaded_cfg.execution_actions[1],
                    "Task constrained-molecular-search prompt.",
                    questions,
                    teacher_chunk_size=15,
                    max_attempts=3,
                )
            assert refusal_calls == 1

            refusal_calls_before_gpt = refusal_calls
            with pytest.raises(TeacherRefusalError, match="content_filter"):
                await _classify_task_with_teacher(
                    hc,
                    loaded_cfg.execution_actions[2],
                    "Task content-filter-trigger prompt.",
                    questions,
                    teacher_chunk_size=15,
                    max_attempts=3,
                )
            assert refusal_calls - refusal_calls_before_gpt == 1

    asyncio.run(_check_direct())

    # 2. run_live_reliability_gate skips refused task and computes metrics on remaining valid task
    sampled = [
        {"task_id": "refused-task", "source_benchmark": "search-swe", "task_text": "constrained-molecular-search"},
        {"task_id": "valid-task", "source_benchmark": "maxxbench", "task_text": "normal coding task"},
    ]
    report, passed_qs = asyncio.run(
        run_live_reliability_gate(
            candidates=questions,
            sampled_tasks=sampled,
            loaded_config=loaded_cfg,
            teacher_chunk_size=15,
            clef_chunk_size=9,
            transport=httpx.MockTransport(refusal_handler),
        )
    )
    assert len(passed_qs) == 30
    assert len(report.skipped_tasks) == 1
    assert report.skipped_tasks[0]["task_id"] == "refused-task"
    assert "refusal" in report.skipped_tasks[0]["reason"]
    assert report.per_question_metrics["q0"].n_tasks == 1

    # 3. If all tasks refuse, run_live_reliability_gate raises RuntimeError
    with pytest.raises(RuntimeError, match="zero valid tasks"):
        asyncio.run(
            run_live_reliability_gate(
                candidates=questions,
                sampled_tasks=[sampled[0]],
                loaded_config=loaded_cfg,
                teacher_chunk_size=15,
                clef_chunk_size=9,
                transport=httpx.MockTransport(refusal_handler),
            )
        )
