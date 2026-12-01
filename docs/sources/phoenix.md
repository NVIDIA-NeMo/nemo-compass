<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Analyze Arize Phoenix traces

Connect Compass to an [Arize Phoenix](https://arize.com/docs/phoenix) project
using the optional [Phoenix Python client](https://github.com/Arize-ai/phoenix/tree/main/packages/phoenix-client). Phoenix is the open-source observability platform;
for the separate Arize AX service, use the [AX guide](arize-ax.md).

## Connect and run

Install the CLI with [uv](../../README.md#start-here):

```bash
uv tool install 'nemo-compass[phoenix]'
```

[Configure your inference model and key](../model-access.md#choose-a-model).
For an authenticated Phoenix deployment, also set `PHOENIX_API_KEY` in `.env`.
An unauthenticated local deployment needs no Phoenix key.

Save this as `config.yaml`, replacing the endpoint, project, and dates:

```yaml
max_tokens: 16384
trace:
  max_traces: 10
  phoenix:
    base_url: http://localhost:6006
    project: default
    from_timestamp: 2026-11-01T00:00:00Z
    to_timestamp: 2026-11-02T00:00:00Z
compass_signals:
  cost_efficiency: true
  tool_issues: false
  grader_failure_patterns: false
  ethos_divergence: false
  user_sentiment: false
```

```bash
compass --config config.yaml
```

This example runs only cost efficiency. Omit `compass_signals` to enable all
signals. Open `insights.yml` if the run produced insights;
[read your results](../results.md) for findings and signal limitations.

From a source checkout, install with `uv sync --extra phoenix`. The dependency
is imported only when Phoenix ingestion runs. This integration has been tested
with client 2.13.0 against Phoenix server 17.23.0.

## Select conversations

`project` accepts a Phoenix project name or ID. Both timestamps are required,
must include a timezone, and select trace start times from the inclusive start
to the exclusive end. `trace.max_traces` defaults to 100 conversations,
selected newest first. Choose a window of completed runs: Compass does not wait
for in-flight traces to finish.

The client handles pagination for trace, span, and span-annotation reads.
Compass discovers traces in overlapping time windows, then reads every page of their spans in batches of trace
IDs without a time restriction. Identical trace summaries repeated across page
boundaries are deduplicated; conflicting summaries fail the load. Time windows
avoid the cursor/sort mismatch in Phoenix 17.23 when spans arrive out of order.
Traces sharing a boundary timestamp are included in full. Children outside the selection window are retained.
It also reads trace and span annotations into `evaluator_results`, including notes.
Client 2.13 has no public trace-annotation reader, so Compass reads that endpoint
through a small REST fallback using the same authenticated connection. Your server
must support the `/v1/projects/{project_identifier}/traces`, `/spans`,
`/trace_annotations`, and `/span_annotations` REST endpoints. The deployment's
`/openapi.json` describes its API.

A single distinct nonempty `session.id` across a trace's spans groups the trace
into that session, with `session_basis: phoenix.session.id`. Conflicting IDs
leave it separate and record a `conflicting_session_ids` loss. Traces without
session IDs remain separate. Selected sessions include their older traces
within the same time window; the limit counts conversations rather than
individual provider traces. A session can extend beyond the configured window.

The shared conversation merger orders session records by start time and ID,
prefixes span IDs with their trace IDs, and places the original trees under a
conversation agent. Recorded turns are joined when recoverable; repeated copied
history is removed. Raw span envelopes, including events and flat OpenInference
attributes, remain under `attributes.phoenix`. Source pointers retain Phoenix
trace IDs. Missing parents, duplicate span IDs, parent cycles, malformed responses,
and repeated pagination cursors fail the load instead of silently losing data.

## Endpoint and authentication

`base_url` overrides `PHOENIX_ENDPOINT`; the default is `http://localhost:6006`.
Use the API base URL without `/v1`. A deployment path prefix is preserved,
including Phoenix Cloud space paths. Keep credentials in the environment,
not YAML or URLs. `PHOENIX_API_KEY` is sent as a Bearer token.

The loader maps OpenInference inputs, outputs, span kinds, model names, token
usage (including cache reads and writes), costs, tool schemas, and tool results.
Missing payloads remain omitted; explicit JSON null remains null. Only an
explicit error status marks a tool result as an error. Trace content is sent to
your configured inference provider during analysis; see [data access](../model-access.md#where-data-goes).

## Client license

Arize [relicensed the Python client to Apache-2.0](https://github.com/Arize-ai/phoenix/commit/ee6f6ee15deca45430aff2732fb5ac7253d82522),
as [confirmed by a maintainer](https://github.com/Arize-ai/phoenix/issues/9890#issuecomment-3554323441).
Client 2.13.0's package metadata and `LICENSE` reflect that change, but its
`IP_NOTICE` still mentions Elastic License 2.0. Compass preserves both original
documents in [the collected notices](../../third_party/NOTICES.txt).
