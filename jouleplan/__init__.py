"""
JoulePlan Python SDK: drop-in OpenAI proxy that cuts AI agent costs 5-10x.

Usage:
    from jouleplan import JoulePlan

    client = JoulePlan(api_key="jp-...")
    response = client.complete("Explain quantum computing")
    print(response.text)
    print(f"Routed to: {response.model} ({response.workflow})")
    print(f"Saved {response.savings_pct:.0f}% vs heavy-pipeline baseline")

Drop-in OpenAI replacement:
    client = JoulePlan(api_key="jp-...")
    response = client.chat.completions.create(
        model="auto",
        messages=[{"role": "user", "content": "Hello"}],
    )
"""

from .client import JoulePlan, JoulePlanResponse, JoulePlanRouting, ChatCompletions, Chat

__version__ = "0.2.0"
__all__ = ["JoulePlan", "JoulePlanResponse", "JoulePlanRouting"]
