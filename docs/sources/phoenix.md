<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Analyze Arize Phoenix traces

Load traces from an [Arize Phoenix](https://arize.com/docs/phoenix) project
with the optional [Phoenix Python client](https://github.com/Arize-ai/phoenix/tree/main/packages/phoenix-client).
For the separate Arize AX service, use the [AX guide](arize-ax.md).

## Connect and run

Install the CLI with [uv](../../README.md#start-here):

```bash
uv tool install 'nemo-compass[phoenix]'
```

Save this as `config.yaml`, replacing the model, endpoint, project, and dates.
See [model access](../model-access.md#choose-a-model) for other inference providers.

```yaml
model: openai/gpt-5.2
max_tokens: 16384
trace:
  phoenix:
    base_url: https://phoenix.example.com
    project: default
    from_timestamp: 2026-11-01T00:00:00Z
    to_timestamp: 2026-11-02T00:00:00Z
```

Keep credentials in `.env` in the same directory:

```dotenv
COMPASS_API_KEY=your-inference-api-key
PHOENIX_API_KEY=your-phoenix-api-key
```

Omit `PHOENIX_API_KEY` if your deployment does not require authentication.
Run Compass from that directory:

```bash
compass --config config.yaml
```

Compass writes `insights.yml` when it finds insights.
See [read your results](../results.md) for findings and signal limitations.

From a source checkout, install with `uv sync --extra phoenix`. The client is
imported only when Phoenix ingestion runs. This integration has been tested
with client 2.13.0 against Phoenix server 17.23.0.

## Select conversations

`project` accepts a Phoenix project name or ID. Both timestamps are required
and must include a timezone. The window includes its start and excludes its end.

If a trace starts inside the window, Compass includes all its spans, even those that finish after the window closes.

Choose a window of completed runs. Compass does not wait for in-flight traces
to finish.

`trace.max_traces` defaults to 100 conversations, selected newest first.
Traces that share a consistent `session.id` form one conversation. The limit
counts conversations, so a selected session can contain several Phoenix traces.
Only traces that start within the window are included, even if the session
extends beyond it.

Traces without a session ID stay separate. Conflicting session IDs also leave
a trace separate and record a `conflicting_session_ids` loss.

## Endpoint and authentication

Set `trace.phoenix.base_url` in YAML, without `/v1`. You can also set
`PHOENIX_ENDPOINT` in the environment. The YAML setting takes priority.
Compass requires an endpoint and stops with an error if neither is set.
Deployment path prefixes, including Phoenix Cloud space paths, are preserved.

Keep API keys in `.env`. Compass sends `PHOENIX_API_KEY` as a Bearer token.

Your server must support the project `traces`, `spans`, `trace_annotations`,
and `span_annotations` endpoints under `/v1/projects/{project_identifier}/`.
Check your deployment's `/openapi.json` for its API.

## Trace data

Compass maps inputs, outputs, span kinds, model names, token usage, costs,
tool schemas, and tool results into its trace format. Token usage includes
cache reads and writes. Missing payloads stay omitted, and explicit JSON null
stays null. Only an explicit error status marks a tool result as an error.

Trace and span annotations, including notes, are stored in `evaluator_results`.
Client 2.13 has no method for reading trace annotations, so Compass reads them
through the REST API.

Within each session, Compass orders traces by start time and ID and combines
their recorded conversations. It prefixes span IDs with their trace IDs and
removes repeated conversation history when it can recover the recorded turns.
Raw span data, including events and OpenInference attributes, stays under
`attributes.phoenix`. Source pointers retain the Phoenix trace IDs.

Compass stops ingestion on missing parents, duplicate span IDs, parent cycles,
malformed responses, or repeated pagination cursors.

Trace content is sent to your configured inference provider during analysis.
See [data access](../model-access.md#where-data-goes).

## Client license

Arize [relicensed the Python client to Apache-2.0](https://github.com/Arize-ai/phoenix/commit/ee6f6ee15deca45430aff2732fb5ac7253d82522),
as [confirmed by a maintainer](https://github.com/Arize-ai/phoenix/issues/9890#issuecomment-3554323441).
Client 2.13.0's package metadata and `LICENSE` reflect that change, but its
`IP_NOTICE` still mentions Elastic License 2.0. Compass preserves both original
documents in [the collected notices](../../third_party/NOTICES.txt).
