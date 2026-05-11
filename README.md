# JoulePlan Python SDK

Drop-in OpenAI proxy that cuts AI agent costs 5-10x. Zero dependencies.

## Install

```bash
pip install jouleplan
```

## Quick start

```python
from jouleplan import JoulePlan

client = JoulePlan(api_key="jp-...")

# Easy question -> small model, one call
response = client.complete("What is 2+2?")
print(response.text)              # "4"
print(response.model)              # "qwen2.5-1.5b"
print(response.workflow)           # "single-pass"
print(f"Saved {response.savings_pct:.0f}% vs heavy-pipeline baseline")

# Hard question -> bigger model, step-by-step reasoning
response = client.complete("Prove that sqrt(2) is irrational by contradiction")
print(response.model)              # "claude-sonnet-4-6"
print(response.workflow)           # "chain-of-thought"
```

## OpenAI drop-in replacement

Switch from OpenAI to JoulePlan in two lines:

```python
# Before
from openai import OpenAI
client = OpenAI(api_key="sk-...")

# After
from jouleplan import JoulePlan
client = JoulePlan(api_key="jp-...")

# Same API; your code doesn't change
response = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

## What you get back

Every response includes routing metadata so you can see what JoulePlan picked
and how much you saved:

```python
response.text                              # the answer
response.model                             # which model JoulePlan picked
response.workflow                          # how it was answered ("chain-of-thought", etc.)
response.savings_pct                       # % cheaper than the heavy-pipeline baseline
response.energy_j                          # estimated energy for this request
response.energy_baseline_j                 # what it would have cost without routing
response.usage.total_tokens                # OpenAI-style token counts
response.routing.workflow_explain          # one-line reason for the routing decision
response.routing.num_llm_calls             # how many LLM calls were made
response.routing.latency_s                 # wall-clock latency
```

## Configuration

```python
client = JoulePlan(
    api_key="jp-...",                       # or JOULEPLAN_API_KEY env var
    base_url="https://jouleplan.com",       # or JOULEPLAN_BASE_URL env var
    timeout=120,
)
```

## Available models

JoulePlan picks from this pool automatically. You can also pin to a specific
model by passing `model="<id>"` instead of `model="auto"`.

| Model              | Tier      | Best for                             |
| ------------------ | --------- | ------------------------------------ |
| `qwen2.5-1.5b`     | Small     | Greetings, factual lookups           |
| `qwen2.5-7b`       | Medium    | Short reasoning, simple summaries    |
| `qwen2.5-14b-awq`  | Large     | Code generation, multi-step QA       |
| `qwen2.5-32b-awq`  | Large     | Hard reasoning, longer outputs       |
| `gpt-4o-mini`      | Frontier  | Mid-difficulty cloud fallback        |
| `gpt-4o`           | Frontier  | OpenAI's flagship                    |
| `claude-sonnet-4-6`| Frontier  | Hardest reasoning, proofs, planning  |

## API reference

### `client.complete(prompt, model="auto", system="", max_tokens=512)`
Simple one-shot completion. Returns a `JoulePlanResponse`.

### `client.chat.completions.create(model, messages, ...)`
OpenAI-compatible chat completion. Returns a `JoulePlanResponse`.

### `client.models()`
List available models on your deployment.

### `client.health()`
Check API health status.

### `client(prompt)`
Shortcut for `client.complete(prompt)`.

## Research

JoulePlan's routing decisions are based on peer-reviewed work on LLM cost
and energy optimization. See [jouleplan.com/research](https://jouleplan.com/research.html)
for the papers and full benchmarks.

## License

MIT.
