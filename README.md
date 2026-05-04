# JoulePlan Python SDK

Energy-aware LLM routing. One API, 7+ models, 63% less energy.

## Install

```bash
pip install jouleplan
```

## Quick Start

```python
from jouleplan import JoulePlan

client = JoulePlan(api_key="jp-...")

# Simple — JoulePlan picks the best model automatically
response = client.complete("What is 2+2?")
print(response.text)       # "4"
print(response.model)      # "qwen2.5-1.5b" (cheapest model, trivial query)
print(response.energy_j)   # 0.015 joules

# Complex query — routes to a bigger model
response = client.complete("Explain the implications of Godel's theorems for AI")
print(response.model)      # "qwen2.5-32b-awq" (harder query, bigger model)
print(response.energy_j)   # 1.2 joules (still 60% less than always using 32B)
```

## OpenAI Drop-in Replacement

Switch from OpenAI to JoulePlan in one line:

```python
# Before
from openai import OpenAI
client = OpenAI(api_key="sk-...")

# After
from jouleplan import JoulePlan
client = JoulePlan(api_key="jp-...")

# Same API — works identically
response = client.chat.completions.create(
    model="auto",  # or specify: "gpt-4o", "claude-sonnet-4", "qwen2.5-7b"
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

## Features

- **Zero dependencies** — pure Python, stdlib only
- **Automatic routing** — `model="auto"` picks the cheapest model that can handle your query
- **Energy metadata** — every response includes energy cost in joules
- **7+ models** — self-hosted Qwen (1.5B to 32B) + GPT-4o + Claude Sonnet
- **OpenAI-compatible** — drop-in replacement, same `chat.completions.create()` interface

## Available Models

| Model | Tier | Energy/1K tokens | Quality |
|-------|------|-------------------|---------|
| `qwen2.5-1.5b` | Small | 0.3J | Trivial tasks |
| `qwen2.5-7b` | Medium | 1.2J | Simple tasks |
| `qwen2.5-14b-awq` | Large | 1.8J | Moderate tasks |
| `qwen2.5-32b-awq` | Large | 3.8J | Complex tasks |
| `gpt-4o-mini` | Medium | 0.5J | Simple tasks |
| `gpt-4o` | Frontier | 2.0J | Hard tasks |
| `claude-sonnet-4` | Frontier | 2.5J | Hardest tasks |

## Configuration

```python
client = JoulePlan(
    api_key="jp-...",                          # or JOULEPLAN_API_KEY env var
    base_url="https://api.jouleplan.ai",       # or JOULEPLAN_BASE_URL env var
    timeout=120,
)
```

## API Reference

### `client.complete(prompt, model="auto", system="", max_tokens=512)`
Simple one-shot completion. Returns `JoulePlanResponse`.

### `client.chat.completions.create(model, messages, ...)`
OpenAI-compatible chat completion. Returns `JoulePlanResponse`.

### `client.models()`
List available models.

### `client.health()`
Check API health status.

### `JoulePlanResponse`
- `.text` — response content
- `.model` — which model was used
- `.energy_j` — estimated energy in joules
- `.routing` — full routing metadata
- `.usage` — token counts
- `.choices` — OpenAI-compatible choices array

## Research

JoulePlan is backed by 7 peer-reviewed papers on LLM energy optimization.
See [jouleplan.ai/research](https://jouleplan.ai/research) for the full story.
