# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Phoenix REST envelopes exercise complete retrieval and OpenInference mapping."""

import copy
import os
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from compass.cli.main import SetupError, _check_environment, _configured_trace_loader, get_config
from compass.compass_signals.tool_issues.signal import detect_trace, to_tool_issue_trace
from trace_ingest.loaders.helper.merge import Record, assemble
from trace_ingest.loaders.phoenix import (
    PhoenixTraceConfig,
    PhoenixTraceLoader,
    PhoenixTraceLoadError,
    _normalize_trace,
    _PhoenixSpan,
)
from trace_ingest.models import UNSET, SpanKind

START = datetime(2026, 11, 1, tzinfo=timezone.utc)
END = datetime(2026, 11, 2, tzinfo=timezone.utc)


def span(key="root", *, trace="trace-a", parent=None, kind="CHAIN", attrs=None, **extra):
    return {
        "id": f"U3Bhbj{key}",
        "name": f"{kind.lower()}-{key}",
        "context": {"trace_id": trace, "span_id": key},
        "span_kind": kind,
        "parent_id": parent,
        "start_time": "2026-11-01T00:00:01Z",
        "end_time": "2026-11-01T00:00:02Z",
        "status_code": "OK",
        "status_message": "",
        "attributes": attrs or {},
        "events": [],
        **extra,
    }


def fixture_spans():
    return [
        span(attrs={"input.value": "question", "output.value": "answer"}),
        span(
            "llm",
            parent="root",
            kind="LLM",
            attrs={
                "llm.model_name": "example-model",
                "llm.token_count.prompt": 100,
                "llm.token_count.completion": 20,
                "llm.token_count.prompt_details.cache_read": 80,
                "llm.token_count.prompt_details.cache_write": 0,
                "llm.cost.total": 0.003,
                "llm.invocation_parameters": '{"temperature":0.2,"model":"example-model"}',
                "llm.tools.0.tool.json_schema": '{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}',
                "output.value": "answer",
            },
        ),
        span("missing", parent="root", kind="TOOL"),
        span(
            "null",
            parent="root",
            kind="TOOL",
            status_code="ERROR",
            status_message="not found",
            attrs={
                "tool.name": "lookup",
                "input.value": '{"key":1}',
                "input.mime_type": "application/json",
                "output.value": "null",
                "output.mime_type": "application/json",
            },
            events=[
                {
                    "name": "exception",
                    "timestamp": "2026-11-01T00:00:02Z",
                    "attributes": {"exception.message": "not found"},
                }
            ],
        ),
    ]


def config(*, project="default", **kwargs):
    return PhoenixTraceConfig(
        project=project,
        from_timestamp=START,
        to_timestamp=END,
        base_url="http://phoenix.test/space",
        **kwargs,
    )


def normalize(rows):
    return _normalize_trace("trace-a", [_PhoenixSpan.model_validate(row) for row in rows])


def transport(respond, base_url="http://phoenix.test/space/"):
    def dispatch(request):
        if request.url.path.endswith("/arize_phoenix_version"):
            return httpx.Response(200, text="17.23.0")
        return respond(request)

    key = os.environ.get("PHOENIX_API_KEY")
    return httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {key}"} if key else {},
        transport=httpx.MockTransport(dispatch),
    )


def page(data, cursor=None):
    return httpx.Response(200, json={"data": data, "next_cursor": cursor})


def summary(trace):
    return {"trace_id": trace, "start_time": START.isoformat(), "end_time": END.isoformat()}


def test_openinference_mapping_preserves_payload_presence_usage_and_raw_events():
    rows = fixture_spans()
    trace = normalize(rows)
    assert trace.model_dump() == normalize(list(reversed(rows))).model_dump()
    (root,) = trace.root_spans
    assert [child.id for child in root.children] == ["llm", "missing", "null"]
    llm, missing, null = root.children
    assert root.kind is SpanKind.CHAIN
    assert llm.model == "example-model" and llm.cost_usd == 0.003
    assert llm.token_counts.model_dump(exclude_none=True) == {
        "input_total": 100,
        "output_tokens": 20,
        "cached_input_tokens": 80,
        "cache_write_tokens": 0,
        "source": "phoenix.openinference",
    }
    assert llm.llm_params == {"temperature": 0.2}
    assert llm.tool_definitions[0].name == "lookup"
    assert llm.tool_definitions[0].raw == rows[1]["attributes"]["llm.tools.0.tool.json_schema"]
    assert missing.output is UNSET and missing.tool_call.results == []
    assert missing.tool_call.call_id == missing.id
    assert null.input == {"key": 1} and null.output is None
    assert null.tool_name == "lookup" and null.error == "not found"
    assert null.tool_call.result_count == 1
    assert null.tool_call.results[0].content is None
    assert null.tool_call.results[0].is_error is True
    assert null.attributes["phoenix"] == rows[3]
    success = normalize([span(kind="TOOL", attrs={"output.value": "ok"})]).root_spans[0]
    assert success.tool_call.results[0].is_error is None
    (promoted,) = assemble([Record(trace, "question", "answer")])
    assert promoted.root_spans[0].kind is SpanKind.AGENT
    assert promoted.root_spans[0].turns is not UNSET


def test_recorded_tool_ids_reach_duplicate_call_detection():
    trace = normalize(
        [
            span(),
            *[
                span(
                    key,
                    parent="root",
                    kind="TOOL",
                    attrs={
                        "tool.id": "call-reused",
                        "tool.name": "lookup",
                        "input.value": {},
                        "output.value": "ok",
                    },
                )
                for key in ("first", "second")
            ],
        ]
    )
    calls = to_tool_issue_trace(trace)
    assert [call.call_id for call in calls.calls] == ["call-reused", "call-reused"]
    assert [finding["issue_type"] for finding in detect_trace(calls)] == ["duplicate_call_id"]


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("duplicate", "Duplicate"),
        ("missing-parent", "missing parent"),
        ("cycle", "cycle"),
        ("wrong-trace", "different trace"),
        ("empty", "no spans"),
    ],
)
def test_rejects_incomplete_or_ambiguous_trees(mutation, match):
    rows = fixture_spans()
    if mutation == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif mutation == "missing-parent":
        rows[1]["parent_id"] = "absent"
    elif mutation == "cycle":
        rows[0]["parent_id"] = "llm"
    elif mutation == "wrong-trace":
        rows[1]["context"]["trace_id"] = "other"
    else:
        rows = []
    with pytest.raises(PhoenixTraceLoadError, match=match):
        normalize(rows)


@pytest.mark.parametrize(
    "project,encoded_project",
    [("default", "default"), ("prod#canary?100%", "prod%23canary%3F100%25")],
)
def test_complete_trace_pagination_annotations_and_newest_conversation_limit(
    monkeypatch, project, encoded_project
):
    monkeypatch.setenv("PHOENIX_API_KEY", "test-secret")
    fetched = []
    session_queries = []
    rows = fixture_spans()
    rows[0]["attributes"]["session.id"] = "session-one"
    # Include a child past the exclusive discovery bound.
    rows[3]["end_time"] = "2026-11-03T00:00:01Z"

    def respond(request):
        assert request.headers["Authorization"] == "Bearer test-secret"
        assert request.url.raw_path.startswith(f"/space/v1/projects/{encoded_project}/".encode())
        params = request.url.params
        resource = request.url.path.rsplit("/", 1)[-1]
        cursor = params.get("cursor")
        if resource == "traces":
            assert params["start_time"] == START.isoformat()
            assert params["end_time"] == END.isoformat()
            if "session_identifier" in params:
                session_queries.append(params["session_identifier"])
                return page([summary("trace-a"), summary("older")])
            return (
                page([summary("trace-a"), summary("other")])
                if cursor
                else page([summary("trace-a")], "next-trace")
            )
        if resource == "spans":
            assert "start_time" not in params and "end_time" not in params
            trace_ids = params.get_list("trace_id")
            fetched.append((trace_ids, cursor))
            selected = []
            for trace_id in trace_ids:
                if trace_id == "trace-a":
                    selected.extend(rows)
                else:
                    attrs = {"session.id": "session-one"} if trace_id == "older" else {}
                    selected.append(span(trace=trace_id, attrs=attrs))
            return (
                page(selected[2:])
                if cursor
                else page(selected[:2], "next-span" if len(selected) > 2 else None)
            )
        if resource == "trace_annotations":
            return page(
                [
                    {
                        "id": "ann-" + trace_id,
                        "name": "quality",
                        "trace_id": trace_id,
                        "result": {"score": 0.0, "label": "bad"},
                        "annotator_kind": "CODE",
                    }
                    for trace_id in params.get_list("trace_ids")
                ]
            )
        assert resource == "span_annotations"
        assert "exclude_annotation_names" not in params
        if "null" not in params.get_list("span_ids"):
            return page([])
        return page(
            [
                {
                    "id": "span-ann-2" if cursor else "span-ann-1",
                    "name": "helpful",
                    "span_id": "null",
                    "result": {"score": 1.0},
                }
            ],
            None if cursor else "ann-next",
        )

    with transport(respond) as client:
        loader = PhoenixTraceLoader(config(project=project, max_traces=1), client)
        (conversation,) = loader.load()
    assert conversation.id == "session:session-one"
    assert session_queries == ["session-one"]
    assert fetched == [
        (["trace-a", "other"], None),
        (["trace-a", "other"], "next-span"),
        (["older"], None),
    ]
    assert len(conversation.evaluator_results) == 4
    assert conversation.session_basis == "phoenix.session.id"
    assert not conversation.losses
    assert loader.describe() == {
        "source": "phoenix",
        "trace_count": 1,
        "span_count": 5,
        "call_count": 2,
        "distinct_cases": 1,
        "distinct_sessions": 1,
        "base_url": "http://phoenix.test/space",
        "project": project,
        "from_timestamp": START.isoformat(),
        "to_timestamp": END.isoformat(),
        "max_traces": 1,
    }


@pytest.mark.parametrize(
    "failure", ["repeated-cursor", "missing-cursor", "http", "malformed", "empty"]
)
def test_pagination_empty_and_sanitized_failures(monkeypatch, failure):
    monkeypatch.delenv("PHOENIX_API_KEY", raising=False)

    def respond(request):
        assert "authorization" not in request.headers
        if failure == "http":
            return httpx.Response(403, text="secret")
        if failure == "missing-cursor":
            return httpx.Response(200, json={"data": []})
        if failure == "malformed":
            return page([{"trace_id": "secret"}])
        return page([], "repeated" if failure == "repeated-cursor" else None)

    with transport(respond) as client:
        loader = PhoenixTraceLoader(config(), client)
        if failure == "empty":
            assert loader.load().trace_count == 0
        else:
            with pytest.raises(PhoenixTraceLoadError) as caught:
                loader.load()
            assert "secret" not in str(caught.value)
        assert loader.describe()["trace_count"] == 0


def test_conflicting_sessions_remain_separate_and_record_a_loss():
    rows = fixture_spans()
    rows[0]["attributes"]["session.id"] = "a"
    rows[1]["attributes"]["session.id"] = "b"
    trace = normalize(rows)
    assert trace.session_id is None
    assert trace.losses[0].code == "conflicting_session_ids"
    assert trace.losses[0].detail == {"session_ids": ["a", "b"]}


def test_cli_config_loader_selection_and_time_validation(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COMPASS_API_KEY", "model-key")
    monkeypatch.delenv("PHOENIX_API_KEY", raising=False)
    run = get_config(
        [
            "--trace.phoenix.project",
            "default",
            "--trace.phoenix.base-url",
            "https://phoenix.test",
            "--trace.phoenix.from-timestamp",
            START.isoformat(),
            "--trace.phoenix.to-timestamp",
            END.isoformat(),
            "--trace.max-traces",
            "3",
        ]
    )
    assert _check_environment(run) == "model-key"
    loader = _configured_trace_loader(run.trace)
    assert isinstance(loader, PhoenixTraceLoader) and loader.config.max_traces == 3
    monkeypatch.setattr("compass.cli.main.load_dotenv", lambda: None)
    monkeypatch.delenv("PHOENIX_ENDPOINT", raising=False)
    assert run.trace.phoenix is not None
    run.trace.phoenix.base_url = None
    with pytest.raises(SetupError, match="PHOENIX_ENDPOINT"):
        _check_environment(run)
    monkeypatch.setenv("PHOENIX_ENDPOINT", "https://phoenix.test")
    assert _check_environment(run) == "model-key"
    with pytest.raises(ValueError, match="timezone"):
        PhoenixTraceConfig(
            project="default", from_timestamp=START.replace(tzinfo=None), to_timestamp=END
        )
    with pytest.raises(ValueError, match="after"):
        PhoenixTraceConfig(project="default", from_timestamp=END, to_timestamp=START)


def test_nulls_empty_tools_and_unreported_usage_stay_distinct():
    root = normalize(
        [
            span(
                kind="LLM",
                attrs={
                    "input.value": None,
                    "output.value": None,
                    "llm.tools": [],
                    "llm.token_count.prompt": True,
                    "llm.token_count.completion": -1,
                },
            )
        ]
    ).root_spans[0]
    assert root.input is None and root.output is None
    assert root.token_counts is None and root.tool_definitions == []
    absent = normalize([span(kind="LLM")]).root_spans[0]
    assert absent.input is UNSET and absent.output is UNSET
    assert absent.tool_definitions is UNSET


@pytest.mark.parametrize("endpoint", [None, "", "   "])
def test_missing_endpoint_fails_before_any_request(monkeypatch, endpoint):
    monkeypatch.delenv("PHOENIX_ENDPOINT", raising=False)
    if endpoint is not None:
        monkeypatch.setenv("PHOENIX_ENDPOINT", endpoint)
    source = PhoenixTraceConfig(
        project="default", from_timestamp=START, to_timestamp=END, base_url=endpoint
    )
    with transport(
        lambda request: pytest.fail("Missing endpoint must not make a request")
    ) as client:
        with pytest.raises(
            PhoenixTraceLoadError, match="set trace.phoenix.base_url.*PHOENIX_ENDPOINT"
        ):
            PhoenixTraceLoader(source, client).load()


def test_endpoint_environment_and_invalid_urls(monkeypatch):
    monkeypatch.setenv("PHOENIX_ENDPOINT", "http://phoenix.test/env-prefix")
    monkeypatch.delenv("PHOENIX_API_KEY", raising=False)
    urls = []

    def respond(request):
        urls.append(str(request.url))
        return page([])

    with transport(respond, base_url="http://phoenix.test/env-prefix/") as client:
        source = PhoenixTraceConfig(project="project id", from_timestamp=START, to_timestamp=END)
        assert PhoenixTraceLoader(source, client).load().trace_count == 0
        assert urls[0].startswith("http://phoenix.test/env-prefix/v1/projects/project%20id/traces?")
        for url in [
            "file:///tmp/traces",
            "https://user:secret@phoenix.test",
            "https://phoenix.test?key=secret",
        ]:
            source = PhoenixTraceConfig(
                project="default", from_timestamp=START, to_timestamp=END, base_url=url
            )
            with pytest.raises(PhoenixTraceLoadError):
                PhoenixTraceLoader(source, client).load()
        assert len(urls) == 1


def test_batches_complete_selection_without_losing_traces_or_order():
    identifiers = [f"trace-{i}" for i in range(53)]
    batches = []

    def respond(request):
        resource = request.url.path.rsplit("/", 1)[-1]
        if resource == "traces":
            return page([summary(identifier) for identifier in identifiers])
        if resource == "spans":
            selected = request.url.params.get_list("trace_id")
            batches.append(selected)
            return page([span(f"span-{key}", trace=key, kind="LLM") for key in reversed(selected)])
        return page([])

    with transport(respond) as client:
        snapshot = PhoenixTraceLoader(config(max_traces=100), client).load()
    assert [trace.id for trace in snapshot] == identifiers
    assert batches == [identifiers[:50], identifiers[50:]]


def test_rejects_conflicting_repeated_trace_summaries():
    changed = {**summary("trace-a"), "end_time": "2026-11-03T00:00:00Z"}
    with transport(lambda request: page([summary("trace-a"), changed])) as client:
        with pytest.raises(PhoenixTraceLoadError, match="Conflicting"):
            PhoenixTraceLoader(config(), client).load()


def test_missing_optional_client_has_install_guidance(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def without_phoenix(name, *args, **kwargs):
        if name == "phoenix.client":
            raise ModuleNotFoundError("phoenix.client")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_phoenix)
    with transport(lambda request: pytest.fail("SDK import must fail before requests")) as client:
        with pytest.raises(PhoenixTraceLoadError, match=r"nemo-compass\[phoenix\]"):
            PhoenixTraceLoader(config(), client).load()


def test_time_windows_cover_out_of_order_ids_and_more_than_one_page_of_timestamp_ties():
    rows = [
        {
            **summary(f"{(i * 73) % 311:03d}"),
            "start_time": (START + timedelta(microseconds=min(i, 120))).isoformat(),
        }
        for i in range(281)
    ]
    ordered = sorted(rows, key=lambda row: (row["start_time"], row["trace_id"]), reverse=True)
    requests = []

    def respond(request):
        params = request.url.params
        resource = request.url.path.rsplit("/", 1)[-1]
        if resource == "traces":
            requests.append(dict(params))
            lower = datetime.fromisoformat(params["start_time"])
            upper = datetime.fromisoformat(params["end_time"])
            selected = [
                row for row in ordered if lower <= datetime.fromisoformat(row["start_time"]) < upper
            ]
            # Reproduce Phoenix 17.23's mismatched cursor and sort columns.
            if cursor := params.get("cursor"):
                selected = [row for row in selected if row["trace_id"] <= cursor]
            limit = int(params["limit"])
            return page(
                selected[:limit], selected[limit]["trace_id"] if len(selected) > limit else None
            )
        if resource == "spans":
            return page(
                [span("span-" + key, trace=key, kind="LLM") for key in params.get_list("trace_id")]
            )
        return page([])

    with transport(respond) as client:
        snapshot = PhoenixTraceLoader(config(max_traces=500), client).load()
    assert [trace.id for trace in snapshot] == [row["trace_id"] for row in ordered]
    assert len(requests) > 3  # Includes paging the complete timestamp-tie bucket.
