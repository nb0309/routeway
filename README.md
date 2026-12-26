# Routeway

In-process Python LLM gateway. One YAML file (or a few Python calls) holds every model; `routeway` picks a candidate, calls any OpenAI-compatible endpoint or Anthropic Messages, and walks `fallback_to` on timeouts, 429s, 5xxs, and empty replies.

No sidecar. No proxy. Application code never hardcodes provider URLs.

## Install

```bash
pip install routeway
```

Python 3.10+. Core stays `httpx` / `pydantic` / `pyyaml`. Framework and sink extras are optional:

```bash
pip install routeway[openai]        # OpenAI-shaped client (CrewAI, AutoGen, …)
pip install routeway[langchain]
pip install routeway[llamaindex]
pip install routeway[pydantic-ai]
pip install routeway[otel]          # OTLP traces
pip install routeway[redis]         # Redis cache
pip install routeway[postgres]      # Postgres trace sink
pip install routeway[all]
```

Contributors:

```bash
pip install -e ".[dev]"
```

## Quick start

```bash
export DEEPINFRA_API_KEY=...   # or OPENAI_API_KEY / OPENROUTER_API_KEY / ANTHROPIC_API_KEY
routeway init --yes
routeway check --offline
```

```python
import asyncio
from routeway import Routeway

async def main() -> None:
    rw = Routeway.from_file("routeway.yaml")
    res = await rw.acomplete(
        messages=[{"role": "user", "content": "Summarise TCP in one sentence."}],
        goal="cheapest",
        tags={"feature": "quickstart"},
    )
    print(res.text)
    print(res.model_alias, res.route_reason, res.cost_usd)

asyncio.run(main())
```

`Routeway.discover()` walks up from the current directory for `routeway.yaml`, or reads `ROUTEWAY_CONFIG`.

Anthropic uses the Messages API when `target` starts with `anthropic/`:

```yaml
claude-heavy:
  target: anthropic/claude-sonnet-4-5
  tier: heavy
  api_key_env: ANTHROPIC_API_KEY
```

## Pin, disable, swap

```python
rw = Routeway.from_file("routeway.yaml")

rw.add_model("local-vllm", "openai/my-model", base_url="http://localhost:8000/v1", tier="light")
rw.disable_model("qwen-light")
rw.use("glm-heavy")  # every call goes here until you `use("auto")`

with rw.pin("llama-light"):
    res = rw.complete(messages=[{"role": "user", "content": "Hi."}])

# Per-call pin, with fallback still on (unless allow_fallback=False)
res = rw.complete(messages=[...], model="gpt-4.1", allow_fallback=False)

# Per-call fallback list is tried before YAML fallback_to, then same-tier, then heavy
res = rw.complete(messages=[...], model="llama-light", fallback=["glm-heavy"])
```

Precedence, highest first: per-call `model=` → `with rw.pin(...)` → `ROUTEWAY_MODEL` → `rw.use()` / YAML `default_model`.

`model="auto"` (the default) picks a **tier**, then scores enabled models in that tier by `cheapest`, `fastest`, or `best`.

Pins skip the decision model. Tools in `extra["tools"]` and prompts that do not fit any light `context_window` are fast-path rules (no decision call). Otherwise Routeway asks the System One model in `decider.model` (`deepinfra/Cloudflare/clef-flash` or TypeSafe Jev) with a trimmed prompt (`max_input_tokens`, default 300). Light wins only when `confidence >= confidence_threshold`; otherwise the heavy tier is used. If the decider is unset, errors, or returns unparseable text, the original goal heuristic runs.

Weak light answers (empty, refusal, bad JSON, output guardrail) still escalate once onto a heavy model via `escalate_weak_light_to_heavy`.

Unpriced models lose to priced ones on `cheapest`; missing tokens or prices yield `cost_usd=None`, never a fake zero.

## Cache and budget

Exact-match cache (in-memory LRU, optional Redis) keys on `tags["tenant"]`, messages, the request pin (`model=` / pin / env / `use`), goal, `response_format`, and `extra`. Hits skip routing and HTTP, set `cache_hit=True`, and mint a new `request_id`. `astream` is never cached.

Spend is accumulated in `rw.ledger` (by tag and model). Unpriced replies and cache hits do not add to the total. `hard_cap_usd` raises `BudgetExceeded` before the next paid call; `soft_cap_usd` still returns the answer with `budget_state="soft_exceeded"`. Per-call `max_cost_usd` remains an auto-routing filter, not a running cap.

```yaml
cache:
  enabled: true
  backend: memory
  max_entries: 1024
  ttl_seconds: 3600

budget:
  hard_cap_usd: 1.00
  soft_cap_usd: 0.80
```

```python
res = rw.complete(
    messages=[{"role": "user", "content": "Hi."}],
    tags={"tenant": "acme", "feature": "summary"},
)
print(res.cache_hit, rw.ledger.snapshot())
```

## Guardrails

Input rails run **before** cache lookup (and before HTTP). Output rails run after each successful provider attempt and feed the existing fallback chain (`retry_on` includes `guardrail_fail`). `astream` runs input rails only.

Built-ins, in default order:

| Phase | Rail | Default behaviour |
| --- | --- | --- |
| input | `prompt_injection` | Block jailbreak-style user text with `GuardrailError` (no HTTP) |
| input | `pii` | Redact emails, phones, SSNs, and `sk-` / Bearer secrets |
| output | `empty_or_refusal` | Treat blank or refusal text as `empty_response` and retry |
| output | `json_schema` | When `response_format` asks for JSON or `schema=` is set, parse and validate |
| output | `pii` | Redact the returned text |

```yaml
guardrails:
  enabled: true
  input: [prompt_injection, pii]
  output: [empty_or_refusal, json_schema, pii]
  redact_pii: true
```

```python
from pydantic import BaseModel
from routeway import GuardrailError, Routeway

class Issue(BaseModel):
    title: str
    severity: str

res = rw.complete(
    messages=[{"role": "user", "content": "Extract the bug as JSON."}],
    response_format="json",
    schema=Issue,
)
print(res.parsed)  # {"title": "...", "severity": "..."}
```

`rw.add_guardrail(rail)` appends a custom hook. Input rails implement `apply(messages)`; output rails implement `apply(text, ctx)` and set `phase = "output"` (the default). Output failures should raise `ProviderError(kind="guardrail_fail")` so fallback can continue.

## Load balancing

After filters and the goal scorer, **auto** takes the winner's **tier** and spreads across remaining candidates in that tier. Pin a model when you want that alias every time.

| Strategy | Behaviour |
| --- | --- |
| `weighted_round_robin` (default) | nginx-style smooth WRR on `weight` |
| `least_latency` | EWMA of successful attempt latency (`alpha=0.3`); unseen endpoints start at 0 so they get probed |
| `least_in_flight` | fewest in-flight `complete` / `acomplete` / `astream` calls; higher `weight` wins ties |

`goal=cheapest` plus WRR therefore **spreads among light-tier candidates**, not "always the single cheapest alias".

`api_key_env` may be a string or a list. Missing env vars are skipped. On HTTP 429, that `(alias, key)` is skipped for `Retry-After` seconds (or 30s) when `respect_rate_limits` is true (the default).

## Fallback and circuit breaker

When fallback is allowed, the attempt chain is:

1. The first hop (pinned alias, or the auto load-balanced pick)
2. Per-call `fallback=[...]`
3. That model's YAML `fallback_to`
4. Remaining enabled same-tier peers
5. Remaining enabled heavy models (if the primary is light and `escalate_weak_light_to_heavy` is true)

HTTP hops are capped at `1 + fallback.max_retries` (default 3). Continue to the next alias only when the error is in `retry_on` (`timeout`, `rate_limit`, `server_error`, `empty_response`, `guardrail_fail`). 401 never falls back. 5xx does not drain other keys of the same model.

A rolling-window circuit breaker is per alias (not per key). After `failure_threshold` timeouts / 5xx / empty replies inside `cooldown_seconds`, that alias is skipped until the cooldown ends, then one probe is allowed. 429 still uses the key cooldown, not the circuit.

```yaml
fallback:
  enabled: true
  max_retries: 2
  retry_on: [timeout, rate_limit, server_error, empty_response, guardrail_fail]
  escalate_weak_light_to_heavy: true
  allow_fallback_when_pinned: true
  circuit_breaker:
    failure_threshold: 5
    cooldown_seconds: 60
```

```yaml
llama-light:
  api_key_env: [DEEPINFRA_API_KEY, DEEPINFRA_API_KEY_2]
```

```bash
routeway lb set least_latency
routeway lb show
```

## Observability and evals

Traces are off until you add sinks. SQLite is the local default in `routeway.example.yaml`. Payload capture is off unless `capture_payloads: true`; prompts and answers are PII-redacted when captured. `on_trace=` is a Python callback sink.

```yaml
observability:
  sinks: [sqlite]          # also stdout, otlp, postgres
  capture_payloads: false
  eval_sample_rate: 0.05   # async online scoring; 0 disables
  sqlite:
    path: .routeway/traces.db
    retention_days: 30
```

Child spans cover input guardrails, cache, routing, and the provider attempt. `routeway[otel]` and `routeway[postgres]` are optional extras. `eval_sample_rate` writes scores back onto the same `request_id`.

Offline replay is JSONL:

```json
{"id": "summary", "messages": [{"role": "user", "content": "Hi."}], "expect": {"not_empty": true}}
```

```bash
routeway eval run evals.jsonl
routeway usage
```

## Framework adapters

Each adapter shares the same `Routeway` registry. `model="auto"` keeps smart routing; pass a registered alias to pin.

```python
from routeway.integrations.openai import RoutewayOpenAI

client = RoutewayOpenAI(gateway=rw)
completion = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Extract customer name and issue type as JSON."}],
    extra_body={"goal": "fastest", "max_cost_usd": 0.01},
)
```

```python
from routeway.integrations.langchain import RoutewayChatModel

llm = RoutewayChatModel(gateway=rw, model="auto", goal="cheapest")
result = await llm.ainvoke("Classify sentiment: The audio quality was crisp and helpful.")
```

```python
from routeway.integrations.llamaindex import RoutewayLlamaLLM

llm = RoutewayLlamaLLM(gateway=rw, model="auto", goal="cheapest")
print(llm.complete("Summarise this ticket.").text)
```

```python
from pydantic import BaseModel
from routeway.integrations.pydantic_ai import RoutewayPydanticModel

class CallInsight(BaseModel):
    topic: str
    escalate: bool

model = RoutewayPydanticModel(gateway=rw, model="auto", goal="cheapest")
# Pass to pydantic_ai.Agent(..., model=model, output_type=CallInsight)
```

CI runs ruff, mypy, and pytest on Python 3.10–3.13. Releases use GitHub Actions OIDC Trusted Publishing: TestPyPI on `v*-rc*` / `v*-test*` tags (or workflow dispatch), PyPI on clean `vX.Y.Z` tags.

## Streaming

```python
async for chunk in rw.astream(messages=[{"role": "user", "content": "Count to 5."}]):
    print(chunk.text, end="", flush=True)
```

## CLI

```bash
routeway init --yes
routeway add local-vllm openai/my-model --base-url http://localhost:8000/v1 --tier light
routeway disable qwen-light
routeway use auto
routeway fallback llama-light qwen-light glm-heavy
routeway list
routeway list --enabled
routeway check
routeway check --offline
routeway route test "Summarise this call in 3 bullets"
routeway lb set least_latency
routeway lb show
routeway eval run evals.jsonl
routeway usage
```

`routeway models list` still works as an alias of `list`. Commands validate before writing; a failed `add` does not clobber `routeway.yaml`.

## Sync vs async

`acomplete` / `astream` are the native API. `complete()` uses a dedicated sync HTTP client — safe to call from non-async code, **not** from a running event loop (use `acomplete` there).
