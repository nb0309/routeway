# Routeway — Python LLM Gateway Plan

Architecture, dead-simple model configuration, smart routing, observability and evals spec, framework adapters, and PyPI release plan for `routeway`.

## Contents

- [Overview & Scope](#overview--scope)
- [Model Configuration & Registry](#model-configuration--registry)
- [CLI Workflow & Commands](#cli-workflow--commands)
- [Request & Smart Routing Pipeline](#request--smart-routing-pipeline)
- [Automatic Fallback & Resilience](#automatic-fallback--resilience)
- [Core Modules](#core-modules)
- [Observability Deep Dive](#observability-deep-dive)
- [Evals Deep Dive](#evals-deep-dive)
- [Framework Integrations](#framework-integrations)
- [Python Package Structure](#python-package-structure)
- [Step-by-Step Build Plan](#step-by-step-build-plan)
- [PyPI Packaging & Release](#pypi-packaging--release)

## Overview & Scope

| Property | Value |
| --- | --- |
| Package name | `routeway` (available on PyPI as of 26 December 2026) |
| Form factor | In-process Python library (no mandatory proxy server or sidecar) |
| Runtime | Python 3.10+, async-first with a synchronous wrapper |
| Model management | Single YAML config or one-line Python API to add, remove, disable, or pin any model |
| Must-have basics | Usage tracking, routing, load balancing, caching, automatic fallback, guardrails |
| Key differentiators | Task-difficulty smart routing, OpenTelemetry observability, offline and online evals |
| Status | Planned — ready for Phase 1 build |

> **Core design rule:** Application code should never hardcode provider details or wire routing boilerplate. Every model lives in one `ModelRegistry` backed by `routeway.yaml` or Python one-liners, so adding, removing, disabling, or pinning a single model takes one line.

## Model Configuration & Registry

*The ModelRegistry is the single source of truth for routing, load balancing, fallback, and cost tracking.*

| Action | YAML / Env | Python one-liner |
| --- | --- | --- |
| Add a model | Add a block under `models:` | `rw.add_model('alias', 'provider/model', tier='light')` |
| Remove a model | Delete its entry in `models:` | `rw.remove_model('alias')` |
| Temporarily disable | Set `enabled: false` | `rw.disable_model('alias')` |
| Set fallback chain | `fallback_to: [qwen-light, glm-heavy]` | `rw.set_fallback('alias', ['qwen-light', 'glm-heavy'])` |
| Point all calls to 1 model | `default_model: glm-heavy` or `ROUTEWAY_MODEL` | `rw.use('glm-heavy')` |
| Point 1 call to 1 model | Not needed | `rw.complete(messages, model='gpt-4.1')` |
| Point a code block to 1 model | Not needed | `with rw.pin('llama-light'): ...` |
| Return to smart routing | `default_model: auto` | `rw.use('auto')` |

### YAML Config

One readable routeway.yaml file holds every model, tier, weight, and toggle. Add a model in 3 lines, disable it with one boolean, or pin the whole project to one model with default_model.

```yaml
# routeway.yaml
# Set default_model to "auto" for smart routing, or any alias to point everything to one model.
default_model: auto
default_goal: cheapest

decider:
  model: deepinfra/Cloudflare/clef-flash
  confidence_threshold: 0.75
  max_input_tokens: 300

load_balancing:
  strategy: weighted_round_robin  # or least_latency, least_in_flight
  respect_rate_limits: true

fallback:
  enabled: true
  max_retries: 2
  retry_on: [timeout, rate_limit, server_error, empty_response, guardrail_fail]
  escalate_weak_light_to_heavy: true
  allow_fallback_when_pinned: true
  circuit_breaker:
    failure_threshold: 5
    cooldown_seconds: 60

observability:
  sinks: [sqlite]  # options: sqlite, stdout, otlp, postgres
  capture_payloads: false
  sqlite:
    path: .routeway/traces.db
    retention_days: 30
  # otlp_endpoint: http://localhost:4318/v1/traces
  # postgres_dsn_env: ROUTEWAY_POSTGRES_DSN

models:
  llama-light:
    target: deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo
    tier: light
    weight: 1.0
    fallback_to: [qwen-light, glm-heavy]
    enabled: true

  qwen-light:
    target: deepinfra/Qwen/Qwen4-35B-A3B
    tier: light
    weight: 0.5
    fallback_to: [glm-heavy]
    enabled: true

  glm-heavy:
    target: deepinfra/zai-org/GLM-5.3
    tier: heavy
    weight: 1.0
    fallback_to: [gpt-4.1]
    enabled: true

  gpt-4.1:
    target: openai/gpt-4.1
    tier: heavy
    weight: 0.5
    enabled: false  # Flip to false to take a model out of rotation without deleting it
```

### Python API

Every registry change is also a one-liner in Python. Adding, removing, disabling, or pointing to a single model takes effect immediately across all callers.

```python
from routeway import Routeway

# Load from file (or start empty with Routeway())
rw = Routeway.from_file("routeway.yaml", watch=True)

# 1. Add a model with an optional explicit fallback chain
rw.add_model(
    "gemma-light",
    "deepinfra/google/gemma-4-31B-it-turbo",
    tier="light",
    fallback_to=["qwen-light", "glm-heavy"],
)
rw.add_model("local-vllm", "openai/my-model", base_url="http://localhost:8000/v1", tier="light")

# 2. Update fallback order, or disable/remove a model — fallback automatically skips it
rw.set_fallback("llama-light", ["gemma-light", "glm-heavy"])
rw.disable_model("qwen-light")
rw.remove_model("local-vllm")

# 3. Point the whole gateway to one model, or switch back to smart routing
rw.use("glm-heavy")   # All calls now go straight to glm-heavy
rw.use("auto")        # Resume smart routing
```

### Pinning & Env

Override routing for a single call, a scoped block, or an entire environment without editing application code.

```python
# Per-call pin with explicit fallback (or allow_fallback=False to fail fast)
res = await rw.acomplete(
    messages=[{"role": "user", "content": "Draft the migration SQL."}],
    model="gpt-4.1",
    fallback=["glm-heavy"],
)

# Strict pin: fail immediately if the pinned model errors
strict = await rw.acomplete(
    messages=[{"role": "user", "content": "Run deterministic benchmark prompt."}],
    model="gpt-4.1",
    allow_fallback=False,
)

# Scoped pin: ideal for tests, evals, or a specific workflow
with rw.pin("llama-light"):
    summary = rw.complete(messages=[{"role": "user", "content": "Summarise this call."}])

# Environment override: point any deployment to one model with zero code changes
# export ROUTEWAY_MODEL=glm-heavy
```

- **Aliases — Short logical names decouple code from provider strings.** Refer to `llama-light` or `glm-heavy` in config and pins; swapping the underlying provider or model version only edits one target string.
- **OpenAI-compat — Add any self-hosted or niche provider with a `base_url`.** Pass `base_url` and `api_key_env` on any model entry to register vLLM, Ollama, Together, Fireworks, or internal endpoints without writing a custom adapter.
- **Live reload — Optional `watch=True` or `rw.reload()` for zero-restart swaps.** Editing `routeway.yaml` validates the new schema atomically before swapping the active registry, keeping the previous config if a typo is introduced.
- **Precedence — Predictable override order when multiple pins exist.** Per-call `model=` overrides `with rw.pin(...)`, which overrides `ROUTEWAY_MODEL`, which overrides `rw.use(...)` and `default_model` in YAML.

## CLI Workflow & Commands

*Run before starting your app to configure, validate, and dry-run routing; apps with watch=True hot-reload changes live.*

Every model, fallback, and routing change can be made from the terminal without hand-editing YAML. Commands validate and write atomically to `routeway.yaml`, so broken edits never overwrite a working config.

| Group | Command | What it does |
| --- | --- | --- |
| Setup | `routeway init` | Interactive wizard that creates `routeway.yaml` and detects provider keys in `.env` |
| Models | `routeway add <alias> <target>` | Adds a model with `--tier`, `--weight`, `--base-url`, and `--fallback` flags |
| Models | `routeway remove <alias>` | Removes a model and prunes it from any fallback chains |
| Models | `routeway disable\|enable <alias>` | Pauses or resumes a model without deleting its config |
| Pinning | `routeway use <alias\|auto>` | Points all traffic to one model, or switches back to `auto` smart routing |
| Fallback | `routeway fallback <alias> <m1> ...` | Sets the ordered fallback chain for a model |
| Balancing | `routeway lb set <strategy>` | Switches between `weighted_round_robin`, `least_latency`, and `least_in_flight` |
| Dry-run | `routeway route test "<prompt>"` | Simulates smart routing, decider confidence, and fallback choice before running the app |
| Health | `routeway check` | Validates YAML, env vars, and fallback links, and pings enabled models |
| Evals | `routeway eval run` | Replays golden prompts against the current `routeway.yaml` before shipping |

## Request & Smart Routing Pipeline

*Every call follows one deterministic pipeline with a single request_id across cache, routing, retries, and evals.*

```mermaid
flowchart TD
  req(["Project Request<br/>auto + goal, or pinned model alias"])
  in_guard["Input Guardrails<br/>PII, injection, policy checks"]
  cache{"Cache Hit?<br/>Exact or semantic lookup"}
  pinned{"Model Pinned or Rule Match?<br/>Per-call, global, env pin, or fast-path rule"}
  decider["Decision Model<br/>Clef-Flash / Jev scores task difficulty"]
  rank["Filter & Score Registry<br/>Enabled models only; budget, health, latency, cost"]
  call["Execute & Load Balance<br/>Weighted or least-latency across providers"]
  verify{"Answer Usable?<br/>Non-empty, valid format, output guardrails"}
  fallback["Fallback or Escalate<br/>Next enabled model or retry on heavy tier"]
  telemetry["Trace, Usage & Sampled Eval<br/>OTel spans, cost ledger, async scorer"]
  done(["Return Response<br/>Answer + model alias + request_id"])

  req --> in_guard
  in_guard --> cache
  cache -->|Yes| telemetry
  cache -->|No| pinned
  pinned -->|Pinned / Matched| rank
  pinned -->|Auto| decider
  decider --> rank
  rank --> call
  call --> verify
  verify -->|Pass| telemetry
  verify -->|Fail / Weak| fallback
  fallback -.-> verify
  telemetry --> done
```

1. **Honour pins immediately.** If a single model is pinned (per-call, scoped block, env var, or `rw.use`), skip the decision model and route straight to that model while still running guardrails, cache, usage tracking, and tracing.
2. **Judge difficulty, not token count.** A long transcript with a simple summary prompt is still a light task; a short reasoning or proof prompt is heavy. Token count only gates whether a request fits a light model's context window.
3. **Use a low-cost decision model with a confidence gate.** Call a System One decision model such as DeepInfra `Cloudflare/clef-flash` ($0.038 per 1M input tokens, output free) or TypeSafe Jev ($0.042 per 1M). Route to the light tier only when confident; otherwise default to the heavy tier.
4. **Trim what the decider reads.** Send only the user instruction and a bounded slice of context (for example 300 tokens) when full context is unnecessary, keeping routing overhead near $0.01 per 1,000 queries.
5. **Escalate weak light-model answers once.** If a light model returns an empty response, malformed JSON, refusal, or fails an output guardrail, `routeway` automatically retries once on the top enabled heavy model.

## Automatic Fallback & Resilience

*Fallback runs automatically on transport errors, provider outages, and weak light-model answers.*

| Trigger | Default behaviour | Configurable |
| --- | --- | --- |
| Timeout / network error | Move immediately to next enabled fallback model | `timeout_ms`, `max_retries` |
| HTTP 429 rate limit | Short jittered backoff or immediate switch to another provider | `retry_on`, backoff policy |
| HTTP 5xx provider error | Switch to next fallback model and increment circuit breaker | `failure_threshold`, `cooldown_seconds` |
| Weak light-model answer | Empty, refusal, or bad JSON escalates once to top heavy model | `escalate_weak_light_to_heavy` |
| Output guardrail failure | Retry on next candidate or stronger tier before returning error | `retry_on: [guardrail_fail]` |

- **Order — Predictable fallback resolution chain.** Checks per-call `fallback=[...]` first, then the model's `fallback_to` list in `routeway.yaml`, then remaining enabled models in the same tier, and finally the heavy tier. Disabled or removed models are always skipped.
- **Circuit — Health-aware circuit breaker prevents retry storms.** After repeated failures within a rolling window, the model opens its circuit for `cooldown_seconds` so subsequent requests skip straight to healthy fallbacks until a probe succeeds.
- **Pinned — Explicit control when a single model is pinned.** Set `allow_fallback_when_pinned: true` (or per-call `allow_fallback=False`) to choose between falling back along `fallback_to` or failing fast for strict benchmarking.
- **Tracing — Every attempt is recorded under the same `request_id`.** Each fallback attempt emits its own child span with failure reason, latency, and cost, and the final `Response` exposes `attempts` so callers can see whether a fallback ran.

## Core Modules

| Module | Responsibility | V1 Implementation |
| --- | --- | --- |
| Model registry | Add, remove, disable, alias, and pin models cleanly | Declarative `routeway.yaml` + Python mutators + atomic `reload()` |
| Usage tracking | Token accounting, cost calculation, and spend caps | Per-request token/cost ledger, tag attribution, soft/hard budget hooks |
| Smart routing | Pick light vs. heavy tier from task difficulty and goal | Fast-path rules + pluggable decision-model adapter + candidate scorer |
| Load balancing | Spread traffic across enabled models, regions, or keys | Weighted round-robin and least-latency with rolling error circuit breaker |
| Caching | Avoid paying twice for identical or repeated requests | Tenant-scoped exact-match LRU in memory; optional Redis backend |
| Automatic fallback | Recover from timeouts, 429s, 5xxs, and weak answers | Ranked enabled candidates, exponential backoff, light-to-heavy escalation |
| Guardrails | Enforce safety, privacy, and output contracts | Ordered pre/post hooks: PII redaction, prompt injection, JSON/Pydantic checks |

## Observability Deep Dive

Observability is built directly into the request lifecycle so one failed or expensive user call can be reconstructed end to end without adding a separate proxy service.

- **Traces — One root span per request, child spans per stage.** Child spans cover input guardrails, cache lookup, pin or decision-model routing, each provider attempt, fallback retries, and output guardrails.
- **Attributes — Decision and cost metadata on every span.** Records `request_id`, `model_alias`, provider target, `route_reason`, decider confidence, `cache_hit`, tokens in/out, `estimated_cost_usd`, time to first token, total latency, and error class.
- **Storage — Pluggable sinks configured in `routeway.yaml` (no plain file logs).** Enable one or combine multiple sinks—SQLite locally for zero-setup querying, stdout JSON or OTLP in production, Postgres for app-owned storage, or a Python `on_trace` callback.
- **Privacy — Prompt and response logging off by default.** Only metadata and timings are emitted unless payload capture is explicitly enabled; when enabled, the redaction layer strips API keys, emails, and phone numbers before export.

| Sink | Best for | Configuration / Extra |
| --- | --- | --- |
| SQLite (default) | Local dev & CLI queries (`routeway usage`, `eval report`) | `.routeway/traces.db` (WAL mode + `retention_days`), built in |
| Stdout JSON | Docker / Kubernetes log collectors (CloudWatch, Loki, Datadog) | `sinks: [stdout]`, built in |
| OpenTelemetry (OTLP) | Langfuse, Arize Phoenix, Tempo, Jaeger, Datadog, Honeycomb | `otlp_endpoint` + `routeway[otel]` |
| Postgres | Storing traces, spend, and evals inside your own app database | `postgres_dsn_env` + `routeway[postgres]` |
| Python callback | Custom pipelines, Slack alerts, or bespoke billing hooks | `on_trace(event)` hook, built in |

## Evals Deep Dive

Evals stay embedded in `routeway` to validate whether smart routing and guardrails hold quality steady while lowering cost.

- **Offline — Versioned replay suite via CLI.** Store golden prompts and expected checks in JSONL. Running `routeway eval run` replays them against the current `routeway.yaml`, threshold, cache, and guardrail config to block regressions in CI.
- **Online — Asynchronous live traffic sampling.** Sample a configurable share of live calls (for example 5%) in a background task so scoring adds zero latency to user-facing requests.
- **Trace link — Attach eval scores to the original `request_id`.** Every online score writes back against the request trace, making it easy to filter weak answers by `model_alias` and tune the decision-model confidence threshold.
- **Scorers — Built-in checks plus a custom scorer hook.** Ships with JSON/schema validity, empty or refusal detection, guardrail-trigger rate, and optional light-vs-heavy shadow comparison, plus a simple Python protocol for domain checks.

## Framework Integrations

*Core stays dependency-light; each framework adapter installs as an optional PyPI extra and shares the same ModelRegistry.*

### Direct Python

Async-first client with a synchronous helper; load models from routeway.yaml or register them inline.

```bash
pip install routeway
```

```python
from routeway import Routeway

rw = Routeway.from_file("routeway.yaml")

# Smart routing (default)
res = await rw.acomplete(
    messages=[{"role": "user", "content": "Summarise this call transcript in 3 bullets."}],
    goal="cheapest",
    tags={"tenant": "acme", "feature": "call_summary"},
)

# Or point directly to one registered alias
exact = await rw.acomplete(
    messages=[{"role": "user", "content": "Audit this SQL query."}],
    model="glm-heavy",
)
print(res.text, res.model_alias, res.route_reason, res.cost_usd)
```

### OpenAI SDK

Drop-in wrapper around the standard OpenAI client interface. Pass model='auto' for smart routing or any registered alias to pin a model.

```bash
pip install routeway[openai]
```

```python
from routeway.integrations.openai import RoutewayOpenAI

client = RoutewayOpenAI(gateway=rw)

completion = client.chat.completions.create(
    model="auto",  # or pass a registered alias like "glm-heavy"
    messages=[{"role": "user", "content": "Extract customer name and issue type as JSON."}],
    extra_body={"goal": "fastest", "max_cost_usd": 0.01},
)
```

### LangChain

Exposes a LangChain BaseChatModel that respects your routeway registry, live model swaps, streaming, and tool calls.

```bash
pip install routeway[langchain]
```

```python
from routeway.integrations.langchain import RoutewayChatModel
from langchain_core.prompts import ChatPromptTemplate

llm = RoutewayChatModel(gateway=rw, model="auto", goal="cheapest")
chain = ChatPromptTemplate.from_template("Classify sentiment: {text}") | llm

result = await chain.ainvoke({"text": "The audio quality was crisp and helpful."})
```

### LlamaIndex

Provides a CustomLLM adapter so RAG pipelines inherit model registry changes, smart routing, and fallbacks automatically.

```bash
pip install routeway[llamaindex]
```

```python
from routeway.integrations.llamaindex import RoutewayLlamaLLM
from llama_index.core import Settings

Settings.llm = RoutewayLlamaLLM(gateway=rw, model="auto", goal="cheapest")
```

### PydanticAI

Custom model adapter that preserves structured output validation and automatically escalates to a heavy model on schema failure.

```bash
pip install routeway[pydantic-ai]
```

```python
from pydantic import BaseModel
from pydantic_ai import Agent
from routeway.integrations.pydantic_ai import RoutewayPydanticModel

class CallInsight(BaseModel):
    topic: str
    escalate: bool

agent = Agent(
    model=RoutewayPydanticModel(gateway=rw, model="auto", goal="cheapest"),
    output_type=CallInsight,
)
result = await agent.run("Customer asked for a refund after three dropped calls.")
```

| Extra | Adapter surface | Goal |
| --- | --- | --- |
| Core (no extra) | `Routeway.acomplete` / `Routeway.complete` | Minimal install with `httpx`, `pydantic`, and `pyyaml` only |
| `[openai]` | `RoutewayOpenAI` client wrapper | Drop-in replacement for OpenAI SDK callers and tools like CrewAI or AutoGen |
| `[langchain]` | `RoutewayChatModel` (`BaseChatModel`) | Native LangChain chains, LCEL, tool binding, and streaming |
| `[llamaindex]` | `RoutewayLlamaLLM` (`CustomLLM`) | Drop-in LLM for LlamaIndex RAG pipelines and agents |
| `[pydantic-ai]` | `RoutewayPydanticModel` | Typed structured outputs with automatic heavy-model retry on validation errors |

## Python Package Structure

Use a standard `src/` layout with `py.typed` for strict type checking, keeping `registry.py` and `config.py` at the top level of the package.

```text
routeway/
├── pyproject.toml
├── README.md
├── routeway.example.yaml        # Starter model registry config
├── src/
│   └── routeway/
│       ├── __init__.py          # Public API: Routeway, ModelSpec, Response
│       ├── py.typed             # PEP 561 typing marker
│       ├── client.py            # Async/sync entrypoints, use(), pin(), reload()
│       ├── registry.py          # ModelRegistry: add, remove, enable/disable, resolve aliases
│       ├── config.py            # YAML/TOML/env loader + optional file watcher
│       ├── cli.py               # `routeway` CLI (init, add, use, fallback, check, route test, eval)
│       ├── types.py             # Request, Response, RouteDecision, Usage
│       ├── routing/
│       │   ├── rules.py         # Fast-path deterministic rules & pin handling
│       │   ├── decider.py       # Decision-model adapter (Clef-Flash, Jev, custom)
│       │   ├── scorer.py        # Cost, latency, error-rate & goal weighting
│       │   └── balancer.py      # Load balancing & circuit breakers
│       ├── providers/
│       │   ├── base.py          # Provider protocol & error normalisation
│       │   ├── openai.py        # OpenAI & any OpenAI-compatible base_url
│       │   ├── deepinfra.py     # DeepInfra chat + decision endpoints
│       │   ├── anthropic.py     # Anthropic Messages API
│       │   └── openrouter.py    # OpenRouter chat + decision endpoints
│       ├── cache/
│       │   ├── base.py          # Cache protocol (tenant-scoped keys)
│       │   ├── memory.py        # In-process LRU + TTL cache
│       │   └── redis.py         # Optional Redis backend
│       ├── guardrails/
│       │   ├── base.py          # Input/output guardrail hook protocol
│       │   ├── builtin.py       # PII redaction, empty/refusal, JSON schema checks
│       │   └── registry.py      # Ordered guardrail execution
│       ├── observability/
│       │   ├── tracing.py       # OpenTelemetry spans & request_id propagation
│       │   ├── usage.py         # Token & cost ledger, budget enforcement
│       │   ├── redaction.py     # Secret/PII scrubbing before log/span export
│       │   └── sinks.py         # SQLite, stdout JSON, Postgres & callback sinks
│       └── evals/
│           ├── runner.py        # Offline dataset replay engine
│           ├── online.py        # Async background traffic sampler
│           └── scorers.py       # Built-in checks + custom scorer protocol
│       └── integrations/
│           ├── openai.py        # Drop-in OpenAI SDK wrapper
│           ├── langchain.py     # BaseChatModel adapter
│           ├── llamaindex.py    # CustomLLM adapter
│           └── pydantic_ai.py   # PydanticAI model adapter
└── tests/
    ├── unit/
    ├── integration/
    └── eval_datasets/
```

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "routeway"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "httpx>=0.27",
    "pydantic>=2.7",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
otel = ["opentelemetry-api>=1.25", "opentelemetry-sdk>=1.25"]
redis = ["redis>=5.0"]
postgres = ["psycopg[binary]>=3.2"]
openai = ["openai>=1.40"]
langchain = ["langchain-core>=0.3"]
llamaindex = ["llama-index-core>=0.11"]
pydantic-ai = ["pydantic-ai>=0.1"]
all = ["routeway[otel,redis,postgres,openai,langchain,llamaindex,pydantic-ai]"]

[project.scripts]
routeway = "routeway.cli:main"
```

## Step-by-Step Build Plan

*Nine sequential, independently testable steps — each ends with a working milestone before moving on.*

1. **Step 1 — Package Scaffold, Model Registry & Core CLI.** Set up `src/routeway/` with `pyproject.toml`, `routeway.yaml` loader, `ModelRegistry` (`add_model`, `remove_model`, `disable_model`, `use`, `pin`, `ROUTEWAY_MODEL` env override, atomic `reload()`), and core CLI commands (`init`, `add`, `remove`, `disable`/`enable`, `use`, `list`, `check`).
2. **Step 2 — Provider Drivers & Core Client.** Build the async/sync `Routeway` client and normalised provider protocol for OpenAI (plus any OpenAI-compatible `base_url`), DeepInfra, Anthropic, and OpenRouter. Exit check: pinned single-model calls and streaming work end to end.
3. **Step 3 — Load Balancing & Multi-Key Pooling.** Implement health-aware weighted round-robin (default), EWMA least-latency, and least-in-flight balancing across same-tier models and multiple API keys per model, automatically skipping disabled or rate-limited targets.
4. **Step 4 — Automatic Fallback & Circuit Breaker.** Wire per-model `fallback_to` chains, tier fallback, retry triggers (`timeout`, `429`, `5xx`), pinned-model `allow_fallback` control, and the rolling-window circuit breaker with cooldown probes.
5. **Step 5 — Caching & Usage/Budget Tracking.** Add tenant-scoped exact-match caching (in-memory LRU + optional Redis extra) and the per-request token and cost ledger with tag attribution and soft/hard spend caps.
6. **Step 6 — Input & Output Guardrails.** Build the ordered pre/post guardrail pipeline with built-in PII redaction, prompt-injection checks, empty/refusal detection, and JSON/Pydantic schema validation.
7. **Step 7 — Smart Routing (Light vs. Heavy).** Implement deterministic fast-path rules (tools, context window, pins), the System One decision-model adapter (`Cloudflare/clef-flash` and TypeSafe Jev), prompt trimming, confidence threshold gating, and one-shot escalation to a heavy model on weak answers.
8. **Step 8 — Observability & Evals.** Wire OpenTelemetry root/child spans with `request_id` propagation, default-off payload capture with secret/PII redaction, pluggable storage sinks (SQLite default, stdout JSON, OTLP, Postgres extra, `on_trace` callback), the offline replay CLI (`routeway eval run`), and async online sampling linked to traces.
9. **Step 9 — Framework Adapters & PyPI Release.** Ship optional extras (`[openai]`, `[langchain]`, `[llamaindex]`, `[pydantic-ai]`), run the Python 3.10–3.13 CI matrix, and publish `routeway` `0.1.0` to TestPyPI and PyPI via OIDC Trusted Publishing.

## PyPI Packaging & Release

*Planned release gates as of 26 December 2026.*

- [ ] Claim `routeway` on PyPI and configure `pyproject.toml` with Hatchling
- [ ] Keep core install limited to `httpx`, `pydantic`, and `pyyaml`; isolate all frameworks as extras
- [ ] Add PEP 561 `py.typed` marker and run `mypy` / `ruff` in CI
- [ ] Run compatibility matrix tests across Python 3.10, 3.11, 3.12, and 3.13
- [ ] Configure GitHub Actions OIDC Trusted Publishing to TestPyPI on PR tags and PyPI on semver releases
- [ ] Publish `0.1.0` with quickstart examples for `routeway.yaml`, model pinning, smart routing, and each framework
