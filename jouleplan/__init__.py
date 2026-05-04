"""
JoulePlan Python SDK — energy-aware LLM routing.

Usage:
    from jouleplan import JoulePlan

    client = JoulePlan(api_key="jp-...")
    response = client.chat("Explain quantum computing")
    print(response.text)
    print(f"Routed to: {response.model}, Energy: {response.energy_j}J")

Drop-in OpenAI replacement:
    client = JoulePlan(api_key="jp-...")
    response = client.chat.completions.create(
        model="auto",
        messages=[{"role": "user", "content": "Hello"}],
    )
"""

from .client import JoulePlan, JoulePlanResponse, ChatCompletions, Chat

__version__ = "0.1.0"
__all__ = ["JoulePlan", "JoulePlanResponse"]
