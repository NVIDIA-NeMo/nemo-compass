# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read complete OpenInference traces using the optional Phoenix client."""

from __future__ import annotations

import heapq
import json
import math
import os
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import batched
from typing import TYPE_CHECKING, Literal
from urllib.parse import quote, urlsplit

import httpx
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

from trace_ingest.loaders.helper.merge import Record, assemble, select_sessions
from trace_ingest.loaders.helper.token_counts import count, token_counts
from trace_ingest.loaders.helper.tool_definitions import tool_definitions
from trace_ingest.loaders.helper.turns import parse_json, run_root
from trace_ingest.loaders.trace_loaders import TraceDescription
from trace_ingest.models import (
    UNSET,
    Loss,
    Span,
    SpanKind,
    ToolCall,
    ToolDefinition,
    ToolResult,
    Trace,
    TraceAggregate,
    TraceSnapshot,
)
from trace_ingest.source_links import validate_source_url

if TYPE_CHECKING:
    from phoenix.client import Client

PHOENIX_DEFAULT_MAX_TRACES = 100
_PAGE_SIZE = 100


class PhoenixTraceLoadError(RuntimeError):
    """The Phoenix selection could not be fetched or normalized completely."""


def validate_phoenix_selection(project: str, start: datetime, end: datetime) -> None:
    """Require a project and an explicit timezone-aware selection window."""
    if not project.strip():
        raise ValueError("Phoenix project must not be blank")
    for value in (start, end):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Phoenix timestamps must include a timezone")
    if end <= start:
        raise ValueError("Phoenix to_timestamp must be after from_timestamp")


@dataclass(frozen=True)
class PhoenixTraceConfig:
    """Select newest Phoenix conversations in a bounded time window."""

    project: str
    from_timestamp: datetime
    to_timestamp: datetime
    base_url: str | None = None
    max_traces: int = PHOENIX_DEFAULT_MAX_TRACES

    def __post_init__(self) -> None:
        validate_phoenix_selection(self.project, self.from_timestamp, self.to_timestamp)
        if self.max_traces < 1:
            raise ValueError("max_traces must be at least 1")


class PhoenixTraceDescription(TraceDescription):
    """Selection and corpus facts without credentials."""

    base_url: str
    project: str
    from_timestamp: str
    to_timestamp: str
    max_traces: int
    span_count: int


class _Context(BaseModel):
    model_config = ConfigDict(strict=True)
    trace_id: str = Field(min_length=1)
    span_id: str = Field(min_length=1)


class _PhoenixSpan(BaseModel):
    """Phoenix's documented JSON span envelope with flat OpenInference attributes."""

    model_config = ConfigDict(extra="allow")
    context: _Context
    name: str
    span_kind: str
    parent_id: str | None = None
    start_time: AwareDatetime
    end_time: AwareDatetime
    status_code: str
    status_message: str = ""
    attributes: dict[str, JsonValue] = Field(default_factory=dict)
    events: list[dict[str, JsonValue]] = Field(default_factory=list)


class _TraceSummary(BaseModel):
    trace_id: str = Field(min_length=1)
    start_time: AwareDatetime
    end_time: AwareDatetime


class _Page(BaseModel):
    model_config = ConfigDict(strict=True)
    data: list[dict[str, JsonValue]]
    next_cursor: str | None


class _Annotation(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str = Field(min_length=1)
    name: str
    result: dict[str, JsonValue] | None = None


@dataclass
class PhoenixTraceLoader:
    """Discover traces, then fetch all spans and annotations of each selected trace."""

    config: PhoenixTraceConfig
    http_client: httpx.Client | None = field(default=None, repr=False)
    _snapshot: TraceSnapshot | None = field(default=None, init=False, repr=False)
    _base_url: str = field(default="", init=False)

    def load(self) -> TraceSnapshot:
        self._snapshot = None
        self._base_url = (self.config.base_url or "").strip() or os.environ.get(
            "PHOENIX_ENDPOINT", ""
        ).strip()
        if not self._base_url:
            raise PhoenixTraceLoadError(
                "Phoenix endpoint is required; set trace.phoenix.base_url in YAML "
                "or PHOENIX_ENDPOINT"
            )
        self._base_url = self._base_url.rstrip("/")
        key = os.environ.get("PHOENIX_API_KEY", "").strip()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            validate_source_url(self._base_url)
            parsed = urlsplit(self._base_url)
            if parsed.scheme not in {"http", "https"} or parsed.query or parsed.fragment:
                raise ValueError("Phoenix base_url must be an HTTP(S) base URL")
            if self.http_client is not None:
                snapshot = self._with_client(self.http_client)
            else:
                with httpx.Client(
                    base_url=self._base_url + "/", headers=headers, timeout=60
                ) as transport:
                    snapshot = self._with_client(transport)
        except PhoenixTraceLoadError:
            raise
        except httpx.HTTPStatusError as error:
            raise PhoenixTraceLoadError(
                f"Phoenix request failed (HTTP {error.response.status_code})"
            ) from error
        except httpx.RequestError as error:
            raise PhoenixTraceLoadError(
                "Phoenix request failed; check URL and connectivity"
            ) from error
        except (ValueError, TypeError, OverflowError) as error:
            # Validation errors can contain source content; keep it out of CLI diagnostics.
            raise PhoenixTraceLoadError("Invalid Phoenix response or configuration") from error
        self._snapshot = snapshot
        return snapshot

    def _with_client(self, transport: httpx.Client) -> TraceSnapshot:
        try:
            from phoenix.client import Client
        except ImportError as error:
            raise PhoenixTraceLoadError(
                "Phoenix ingestion requires the optional dependency: "
                'install "nemo-compass[phoenix]" (source checkout: uv sync --extra phoenix)'
            ) from error
        guard = _page_guard()
        transport.event_hooks["response"].append(guard)
        try:
            return self._load(Client(http_client=transport), transport)
        finally:
            transport.event_hooks["response"].remove(guard)

    def _load(self, client: Client, transport: httpx.Client) -> TraceSnapshot:
        cache: dict[str, Record] = {}

        def records(session_id: str | None = None) -> Iterator[Record]:
            summaries = self._trace_ids(self._trace_summaries(client, session_id))
            for batch in batched(summaries, min(50, self.config.max_traces + 1)):
                missing = [trace_id for trace_id in batch if trace_id not in cache]
                if missing:
                    cache.update(self._fetch_traces(client, transport, missing))
                yield from (cache[trace_id] for trace_id in batch)

        selected, partial = select_sessions(
            records(),
            key=lambda record: (
                ("session", record.trace.session_id)
                if record.trace.session_id
                else ("trace", record.trace.id)
            ),
            item_id=lambda record: record.trace.id,
            limit=self.config.max_traces,
            reread=records,
        )
        return TraceSnapshot(assemble(selected, partial=partial))

    def _trace_summaries(
        self, client: Client, session_id: str | None
    ) -> Iterator[Mapping[str, object]]:
        # Phoenix 17.23 sorts by time but bounds cursors by row ID, which can skip
        # out-of-order ingestions. Read one SDK page per time window instead.
        upper = self.config.to_timestamp
        while upper > self.config.from_timestamp:
            rows = client.traces.get_traces(
                project_identifier=quote(self.config.project, safe=""),
                start_time=self.config.from_timestamp,
                end_time=upper,
                sort="start_time",
                order="desc",
                session_id=session_id,
                limit=_PAGE_SIZE,
                timeout=60,
            )
            if not rows:
                break
            summaries = [_TraceSummary.model_validate(row) for row in rows]
            if any(
                not self.config.from_timestamp <= summary.start_time < upper
                for summary in summaries
            ):
                raise PhoenixTraceLoadError("Phoenix returned a trace outside the selection window")
            yield from rows
            if len(rows) < _PAGE_SIZE:
                break
            oldest = min(summary.start_time for summary in summaries)
            boundary = oldest + timedelta(microseconds=1)
            if boundary >= upper:
                # All rows have the same microsecond timestamp. Within this bucket,
                # the time sort's ID tiebreaker agrees with the server's cursor bounds.
                bucket = client.traces.get_traces(
                    project_identifier=quote(self.config.project, safe=""),
                    start_time=oldest,
                    end_time=boundary,
                    sort="start_time",
                    order="desc",
                    session_id=session_id,
                    limit=sys.maxsize,
                    timeout=60,
                )
                if any(_TraceSummary.model_validate(row).start_time != oldest for row in bucket):
                    raise PhoenixTraceLoadError(
                        "Phoenix returned a trace outside its timestamp bucket"
                    )
                yield from bucket
                upper = oldest
            else:
                # Keep the boundary timestamp inclusive so ties are not dropped.
                upper = boundary

    def _trace_ids(self, rows: Iterable[Mapping[str, object]]) -> Iterator[str]:
        seen: dict[str, _TraceSummary] = {}
        for raw in rows:
            summary = _TraceSummary.model_validate(raw)
            if summary.end_time < summary.start_time:
                raise PhoenixTraceLoadError("Phoenix trace ends before it starts")
            if summary.trace_id in seen:
                # Phoenix versions using GlobalID cursors can repeat the page boundary.
                if summary != seen[summary.trace_id]:
                    raise PhoenixTraceLoadError("Conflicting Phoenix trace summaries")
                continue
            seen[summary.trace_id] = summary
            yield summary.trace_id

    def _fetch_traces(
        self, client: Client, transport: httpx.Client, trace_ids: list[str]
    ) -> dict[str, Record]:
        # Batch by trace ID without span times: children can extend beyond the window.
        groups: dict[str, list[_PhoenixSpan]] = {trace_id: [] for trace_id in trace_ids}
        rows = client.spans.get_spans(
            project_identifier=quote(self.config.project, safe=""),
            trace_ids=trace_ids,
            limit=sys.maxsize,
            timeout=60,
        )
        for row in rows:
            span = _PhoenixSpan.model_validate(row)
            if span.context.trace_id not in groups:
                raise PhoenixTraceLoadError("Phoenix span belongs to an unselected trace")
            groups[span.context.trace_id].append(span)
        traces = {trace_id: _normalize_trace(trace_id, spans) for trace_id, spans in groups.items()}
        self._add_annotations(
            client, transport, "trace", {trace_id: [trace] for trace_id, trace in traces.items()}
        )
        owners: dict[str, list[Trace]] = {}
        for trace_id, spans in groups.items():
            for span in spans:
                owners.setdefault(span.context.span_id, []).append(traces[trace_id])
        identifiers = list(owners)
        for batch in batched(identifiers, _PAGE_SIZE):
            self._add_annotations(client, transport, "span", {key: owners[key] for key in batch})
        records = {}
        for trace in traces.values():
            root = run_root(trace)
            records[trace.id] = Record(
                trace,
                conversation_input=root.input if root is not None else UNSET,
                conversation_output=root.output if root is not None else UNSET,
            )
        return records

    def _add_annotations(
        self,
        client: Client,
        transport: httpx.Client,
        target: Literal["span", "trace"],
        owners: dict[str, list[Trace]],
    ) -> None:
        resource = f"{target}_annotations"
        rows: Iterable[Mapping[str, object]]
        if target == "span":
            rows = client.spans.get_span_annotations(
                project_identifier=quote(self.config.project, safe=""),
                span_ids=list(owners),
                exclude_annotation_names=[],
                limit=_PAGE_SIZE,
                timeout=60,
            )
        else:
            rows = self._trace_annotations(transport, list(owners))
        for raw in rows:
            annotation = _Annotation.model_validate(raw)
            identifier = raw.get(f"{target}_id")
            if not isinstance(identifier, str) or identifier not in owners:
                raise PhoenixTraceLoadError("Phoenix annotation belongs to an unselected trace")
            candidates = owners[identifier]
            if len(candidates) != 1:
                raise PhoenixTraceLoadError("Phoenix annotation has an ambiguous span ID")
            trace = candidates[0]
            key = f"phoenix/{resource}/{annotation.id}/{annotation.name}"
            if key in trace.evaluator_results:
                raise PhoenixTraceLoadError("Duplicate Phoenix annotation ID")
            trace.evaluator_results[key] = annotation.model_dump(mode="json", exclude_unset=True)

    def _trace_annotations(
        self, transport: httpx.Client, trace_ids: list[str]
    ) -> Iterator[dict[str, JsonValue]]:
        # phoenix-client 2.13 has no public reader for trace annotations.
        url = f"v1/projects/{quote(self.config.project, safe='')}/trace_annotations"
        params: dict[str, str | int | list[str]] = {"trace_ids": trace_ids, "limit": _PAGE_SIZE}
        while True:
            response = transport.get(url, params=params, timeout=60)
            response.raise_for_status()
            page = _Page.model_validate(response.json())
            yield from page.data
            if page.next_cursor is None:
                break
            params["cursor"] = page.next_cursor

    def describe(self) -> PhoenixTraceDescription:
        trace_count = span_count = call_count = 0
        cases: set[str] = set()
        sessions: set[str] = set()
        for trace in self._snapshot if self._snapshot is not None else ():
            trace_count += 1
            cases.add(trace.case_id or trace.id)
            if trace.session_id:
                sessions.add(trace.session_id)
            for span in _walk(trace.root_spans):
                span_count += "phoenix" in span.attributes
                call_count += span.kind is SpanKind.TOOL
        return PhoenixTraceDescription(
            source="phoenix",
            trace_count=trace_count,
            span_count=span_count,
            call_count=call_count,
            distinct_cases=len(cases),
            distinct_sessions=len(sessions),
            base_url=self._base_url,
            project=self.config.project,
            from_timestamp=self.config.from_timestamp.isoformat(),
            to_timestamp=self.config.to_timestamp.isoformat(),
            max_traces=self.config.max_traces,
        )


def _page_guard() -> Callable[[httpx.Response], None]:
    """Reject malformed SDK pages and cursor cycles instead of silently truncating."""
    seen: set[str] = set()

    def check(response: httpx.Response) -> None:
        path = response.request.url.path
        if not response.is_success or "/v1/projects/" not in path:
            return
        if path.rsplit("/", 1)[-1] not in {
            "traces",
            "spans",
            "span_annotations",
            "trace_annotations",
        }:
            return
        response.read()
        page = _Page.model_validate(response.json())
        if not response.request.url.params.get("cursor"):
            seen.clear()
        if page.next_cursor is not None:
            if not page.data or not page.next_cursor or page.next_cursor in seen:
                raise PhoenixTraceLoadError("Phoenix pagination cursor is empty or repeated")
            seen.add(page.next_cursor)

    return check


def _walk(roots: list[Span]) -> Iterator[Span]:
    pending = list(reversed(roots))
    while pending:
        span = pending.pop()
        yield span
        pending.extend(reversed(span.children))


def _payload(attrs: dict[str, JsonValue], field: str) -> JsonValue | UNSET:
    key = f"{field}.value"
    if key not in attrs:
        return UNSET
    value = attrs[key]
    if attrs.get(f"{field}.mime_type") == "application/json" and isinstance(value, str):
        return json.loads(value)
    return value


def _cost(value: JsonValue | None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def _declared_tools(attrs: dict[str, JsonValue]) -> list[ToolDefinition] | UNSET:
    """Read Phoenix's flat, numerically indexed OpenInference tool schemas."""
    schemas = []
    for key, value in attrs.items():
        if match := re.fullmatch(r"llm\.tools\.([0-9]+)\.tool\.json_schema", key):
            schemas.append((int(match[1]), value))
    schemas.sort(key=lambda item: item[0])
    if not schemas:
        return [] if attrs.get("llm.tools") == [] else UNSET
    definitions = tool_definitions([parse_json(value) for _, value in schemas])
    assert definitions is not None
    for definition, (_, value) in zip(definitions, schemas, strict=True):
        definition.raw = value
    return definitions


def _normalize_span(provider: _PhoenixSpan) -> Span:
    attrs = provider.attributes
    kind = (
        SpanKind(provider.span_kind)
        if provider.span_kind in SpanKind._value2member_map_
        else SpanKind.UNKNOWN
    )
    output = _payload(attrs, "output")
    error = provider.status_message or "ERROR" if provider.status_code == "ERROR" else None
    span = Span(
        id=provider.context.span_id,
        kind=kind,
        start_time=provider.start_time,
        end_time=provider.end_time,
        input=_payload(attrs, "input"),
        output=output,
        error=error,
        model=attrs.get("llm.model_name") if isinstance(attrs.get("llm.model_name"), str) else None,
        cost_usd=_cost(attrs.get("llm.cost.total")),
        token_counts=token_counts(
            input_total=count(attrs.get("llm.token_count.prompt")),
            output_tokens=count(attrs.get("llm.token_count.completion")),
            cached_input_tokens=count(attrs.get("llm.token_count.prompt_details.cache_read")),
            cache_write_tokens=count(attrs.get("llm.token_count.prompt_details.cache_write")),
            source="phoenix.openinference",
        ),
        attributes={"phoenix": provider.model_dump(mode="json", exclude_unset=True)},
    )
    if kind is SpanKind.TOOL:
        name = attrs.get("tool.name")
        span.tool_name = name if isinstance(name, str) else provider.name
        results = (
            []
            if output is UNSET
            else [ToolResult(content=output, is_error=True if error else None)]
        )
        call_id = attrs.get("tool.id")
        span.tool_call = ToolCall(
            call_id=call_id if isinstance(call_id, str) and call_id else span.id,
            result_count=len(results),
            results=results,
        )
    if kind in (SpanKind.AGENT, SpanKind.LLM):
        span.tool_definitions = _declared_tools(attrs)
    if kind is SpanKind.LLM:
        params = parse_json(attrs.get("llm.invocation_parameters"))
        if isinstance(params, dict):
            span.llm_params = {
                k: v for k, v in params.items() if k not in {"model", "tools", "messages", "prompt"}
            }
    return span


def _normalize_trace(trace_id: str, providers: list[_PhoenixSpan]) -> Trace:
    by_id = {span.context.span_id: span for span in providers}
    if len(by_id) != len(providers):
        raise PhoenixTraceLoadError(f"Duplicate Phoenix span ID in trace {trace_id}")
    if not by_id:
        raise PhoenixTraceLoadError(f"Phoenix trace {trace_id} has no spans")
    children: dict[str, list[str]] = {key: [] for key in by_id}
    roots = []
    for key, provider in by_id.items():
        if provider.context.trace_id != trace_id:
            raise PhoenixTraceLoadError("Phoenix span belongs to a different trace")
        if not provider.parent_id:
            roots.append(key)
        elif provider.parent_id not in by_id:
            raise PhoenixTraceLoadError(f"Phoenix trace {trace_id} is incomplete: missing parent")
        else:
            children[provider.parent_id].append(key)

    def order(key: str) -> tuple[datetime, str]:
        return by_id[key].start_time, key

    ready = [(order(key), key) for key in roots]
    heapq.heapify(ready)
    normalized: dict[str, Span] = {}
    while ready:
        _, key = heapq.heappop(ready)
        provider = by_id[key]
        span = _normalize_span(provider)
        normalized[key] = span
        if provider.parent_id:
            normalized[provider.parent_id].children.append(span)
        for child in children[key]:
            heapq.heappush(ready, (order(child), child))
    if len(normalized) != len(by_id):
        raise PhoenixTraceLoadError(f"Phoenix trace {trace_id} contains a parent cycle")
    sessions = {
        value
        for span in providers
        if isinstance(value := span.attributes.get("session.id"), str) and value
    }
    session_id = next(iter(sessions)) if len(sessions) == 1 else None
    return Trace(
        id=trace_id,
        session_id=session_id,
        session_basis="phoenix.session.id" if session_id is not None else None,
        root_spans=[normalized[key] for key in sorted(roots, key=order)],
        aggregate=TraceAggregate(
            latency_ms=(
                max(s.end_time for s in providers) - min(s.start_time for s in providers)
            ).total_seconds()
            * 1000
        ),
        attributes={"source_pointer": {"provider": "phoenix", "trace_id": trace_id}},
        losses=[Loss(code="conflicting_session_ids", detail={"session_ids": sorted(sessions)})]
        if len(sessions) > 1
        else [],
    )
