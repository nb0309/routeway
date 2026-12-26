# Routeway

An in-process Python LLM gateway. Register every model once, then call `complete()` — Routeway picks a provider, retries on failure, and keeps URLs and keys out of application code.

No sidecar. No proxy. `pip install routeway` and a `routeway.yaml`.

```python
from routeway import Routeway

rw = Routeway.discover()  # walks up for routeway.yaml, or ROUTEWAY_CONFIG
res = rw.complete(
    [{"role": "user", "content": "Summarise TCP in one sentence."}],
    goal="cheapest",
)
print(res.text)
```

## Install

```bash
pip install routeway
```

Python 3.10+. The core depends on `httpx`, `pydantic`, and `pyyaml` only.

```bash
export OPENAI_API_KEY=sk-...          # or DEEPINFRA_API_KEY / ANTHROPIC_API_KEY / OPENROUTER_API_KEY
routeway init --yes
routeway check --offline
```

`routeway init` writes a starter `routeway.yaml` from the keys it finds in the environment or a `.env` file.

## Drop into existing code

Keep your current call sites. Point them at a `Routeway` gateway instead of a hardcoded model.

### OpenAI SDK, CrewAI, AutoGen

```bash
pip install routeway[openai]
```

```python
from routeway import Routeway
from routeway.integrations.openai import RoutewayOpenAI

rw = Routeway.discover()
client = RoutewayOpenAI(gateway=rw)

completion = client.chat.completions.create(
    model="auto",  # or a registry alias like "glm-heavy"
    messages=[{"role": "user", "content": "Extract the customer name as JSON."}],
    extra_body={"goal": "fastest", "max_cost_usd": 0.01},
)
print(completion.choices[0].message.content)
```

`model="auto"` uses smart routing. Any registered alias pins that model (fallback still runs unless you pass `allow_fallback=False`).

### LangChain

```bash
pip install routeway[langchain]
```

```python
from routeway.integrations.langchain import RoutewayChatModel

llm = RoutewayChatModel(gateway=rw, model="auto", goal="cheapest")
result = await llm.ainvoke("Classify sentiment: The audio was crisp and helpful.")
```

### LlamaIndex

```bash
pip install routeway[llamaindex]
```

```python
from llama_index.core import Settings
from routeway.integrations.llamaindex import RoutewayLlamaLLM

Settings.llm = RoutewayLlamaLLM(gateway=rw, model="auto", goal="cheapest")
```

### PydanticAI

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

### Plain Python

```python
from routeway import Routeway

rw = Routeway.from_file("routeway.yaml")

res = await rw.acomplete(
    [{"role": "user", "content": "Summarise this call in 3 bullets."}],
    goal="cheapest",
    tags={"tenant": "acme", "feature": "call_summary"},
)
print(res.text, res.model_alias, res.route_reason, res.cost_usd)
```

`acomplete` / `astream` are the native API. `complete()` is safe from non-async code; do not call it from a running event loop.

```python
async for chunk in rw.astream([{"role": "user", "content": "Count to 5."}]):
    print(chunk.text, end="", flush=True)
```

## Register models once

Aliases live in `routeway.yaml`. Application code never sees provider URLs.

```yaml
default_model: auto
default_goal: cheapest

models:
  llama-light:
    target: deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo
    tier: light
    fallback_to: [glm-heavy]
    api_key_env: DEEPINFRA_API_KEY
    pricing:
      input_per_mtok: 0.06
      output_per_mtok: 0.06

  glm-heavy:
    target: deepinfra/zai-org/GLM-5.3
    tier: heavy
    api_key_env: DEEPINFRA_API_KEY
    pricing:
      input_per_mtok: 0.50
      output_per_mtok: 1.50

  gpt-4.1:
    target: openai/gpt-4.1
    tier: heavy
    enabled: false
    api_key_env: OPENAI_API_KEY
```

`target` is `provider/model-id`. OpenAI-compatible endpoints (DeepInfra, OpenRouter, vLLM, …) use the Chat Completions API. Anthropic uses Messages when the target starts with `anthropic/`:

```yaml
claude-heavy:
  target: anthropic/claude-sonnet-4-5
  tier: heavy
  api_key_env: ANTHROPIC_API_KEY
```

Or register from Python:

```python
rw = Routeway.discover()
rw.add_model("local-vllm", "openai/my-model", base_url="http://localhost:8000/v1", tier="light")
rw.disable_model("qwen-light")
rw.use("glm-heavy")           # pin until rw.use("auto")
```

See [`routeway.example.yaml`](routeway.example.yaml) for load balancing, cache, budget, guardrails, and traces.

## Everyday calls

| You want | Do this |
| --- | --- |
| Cheapest / fastest / best in the registry | `goal="cheapest"` (default is YAML `default_goal`) |
| One specific model | `model="glm-heavy"` |
| Pin a block of code | `with rw.pin("llama-light"):` |
| JSON / Pydantic | `response_format="json", schema=MyModel` → `res.parsed` |
| Attribute spend | `tags={"tenant": "acme", "feature": "summary"}` |
| Cap this call | `max_cost_usd=0.01` (filters auto-routing) |
| No fallback | `allow_fallback=False` |
| Extra fallbacks this call | `fallback=["glm-heavy"]` |

Pin order, highest first: `model=` → `with rw.pin(...)` → `ROUTEWAY_MODEL` → `rw.use()` / YAML `default_model`.

```python
from pydantic import BaseModel

class Issue(BaseModel):
    title: str
    severity: str

res = rw.complete(
    [{"role": "user", "content": "Extract the bug as JSON."}],
    response_format="json",
    schema=Issue,
)
print(res.parsed)
```

## What you get without extra config

`routeway init` turns these on. Tune them in YAML when you need to.

| | |
| --- | --- |
| **Routing** | `auto` scores light vs heavy (`cheapest` / `fastest` / `best`). A small decision model can pick the tier; pins and tool calls skip it. |
| **Fallback** | Timeouts, 429s, 5xx, empty replies, and failed JSON walk `fallback_to`, then same-tier peers, then a heavy model. |
| **Keys** | `api_key_env` can be a list. 429s cool that key down; other keys keep serving. |
| **Cache** | Exact-match in-memory LRU (optional Redis). Hits set `res.cache_hit`. Streams are never cached. |
| **Budget** | `rw.ledger` by tag and model. `hard_cap_usd` raises `BudgetExceeded`; `soft_cap_usd` still returns the answer. |
| **Guardrails** | Prompt-injection block, PII redaction, empty/refusal retry, JSON schema check. |
| **Traces** | Off until you add sinks (`sqlite`, `stdout`, `otlp`, `postgres`, or `on_trace=`). |

Unpriced models lose on `cheapest`. Missing tokens or prices yield `cost_usd=None`, never a fake zero.

## CLI

One-shot commands still work. On a TTY, `routeway` with no arguments opens an interactive session (Claude-style boxed prompt and slash commands). That path needs the extra:

```bash
pip install routeway[tui]
routeway
routeway tui --config staging.yaml
```

| Slash | What it does |
| --- | --- |
| `/help` | Command palette |
| `/show` `[--stored]` | Active config (defaults filled in) |
| `/list` `[--enabled]` | Model table |
| `/check` `[--offline]` | Validate YAML, keys, optional ping |
| `/add` `/remove` `/enable` `/disable` | Registry |
| `/use` `/fallback` | Default model and fallback chain |
| `/route test "..."` | Dry-run routing |
| `/lb show` `/lb set` | Load balancing |
| `/usage` | SQLite spend |
| `/init PATH` | Create another yaml (does not overwrite the default) |
| `/config PATH` | Switch the file this session uses |
| `/reload` | Re-read yaml from disk |
| `/quit` | Exit |

A second yaml is not auto-discovered. Point the session at it with `routeway tui --config staging.yaml` or `/config staging.yaml`.

```bash
routeway init --yes
routeway init staging.yaml --yes          # second file; does not overwrite routeway.yaml
routeway show                             # dump the active config (defaults filled in)
routeway show --config staging.yaml
routeway add local-vllm openai/my-model --base-url http://localhost:8000/v1 --tier light
routeway disable qwen-light
routeway use auto
routeway fallback llama-light qwen-light glm-heavy
routeway list
routeway check
routeway check --offline
routeway route test "Summarise this call in 3 bullets"
routeway lb set least_latency
routeway eval run evals.jsonl
routeway usage
```

`init` writes `./routeway.yaml` unless you pass a path. Extra files are not auto-discovered — pass `--config path.yaml` or set `ROUTEWAY_CONFIG`. `show` prints the file in use, then the resolved YAML (`--stored` omits defaulted fields).

Commands validate before writing; a failed `add` does not clobber `routeway.yaml`.

Offline evals are JSONL:

```json
{"id": "summary", "messages": [{"role": "user", "content": "Hi."}], "expect": {"not_empty": true}}
```

## Optional extras

| Extra | When |
| --- | --- |
| `routeway[openai]` | OpenAI-shaped client for CrewAI, AutoGen, and other SDK callers |
| `routeway[langchain]` | `RoutewayChatModel` |
| `routeway[llamaindex]` | `RoutewayLlamaLLM` |
| `routeway[pydantic-ai]` | `RoutewayPydanticModel` |
| `routeway[tui]` | Interactive `routeway` / `routeway tui` session |
| `routeway[redis]` | Redis cache |
| `routeway[otel]` | OTLP traces |
| `routeway[postgres]` | Postgres trace sink |
| `routeway[all]` | Everything above |

```bash
pip install routeway[langchain,otel]
```

## License

Apache 2.0.
