"""
JoulePlan client — minimal, zero-dependency Python SDK.

Designed to feel like the OpenAI SDK but with energy metadata.
No dependencies beyond the standard library.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


# ── Response types ────────────────────────────────────────────────────────────

@dataclass
class JoulePlanUsage:
    """Token usage statistics."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class JoulePlanRouting:
    """Energy-aware routing metadata (JoulePlan-specific)."""
    routed_model: str = ""
    reasoning_effort: str = "none"
    estimated_energy_j: float = 0.0
    latency_s: float = 0.0
    request_number: int = 0


@dataclass
class JoulePlanMessage:
    """A chat message."""
    role: str = "assistant"
    content: str = ""


@dataclass
class JoulePlanChoice:
    """A completion choice."""
    index: int = 0
    message: JoulePlanMessage = field(default_factory=JoulePlanMessage)
    finish_reason: str = "stop"


@dataclass
class JoulePlanResponse:
    """Response from the JoulePlan API.

    Access the text directly:
        response.text  # "The answer is 42"

    Or use OpenAI-compatible fields:
        response.choices[0].message.content
        response.usage.total_tokens

    JoulePlan routing info:
        response.routing.routed_model      # "qwen2.5-7b"
        response.routing.estimated_energy_j # 0.42
        response.model                     # "qwen2.5-7b"
        response.energy_j                  # 0.42
    """
    id: str = ""
    object: str = "chat.completion"
    created: int = 0
    model: str = ""
    choices: list[JoulePlanChoice] = field(default_factory=list)
    usage: JoulePlanUsage = field(default_factory=JoulePlanUsage)
    routing: JoulePlanRouting = field(default_factory=JoulePlanRouting)

    @property
    def text(self) -> str:
        """Shortcut: get the response text."""
        if self.choices:
            return self.choices[0].message.content
        return ""

    @property
    def energy_j(self) -> float:
        """Shortcut: estimated energy in joules."""
        return self.routing.estimated_energy_j

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JoulePlanResponse":
        """Parse API JSON into a typed response."""
        choices = []
        for c in data.get("choices", []):
            msg = c.get("message", {})
            choices.append(JoulePlanChoice(
                index=c.get("index", 0),
                message=JoulePlanMessage(
                    role=msg.get("role", "assistant"),
                    content=msg.get("content", ""),
                ),
                finish_reason=c.get("finish_reason", "stop"),
            ))

        usage_data = data.get("usage", {})
        usage = JoulePlanUsage(
            prompt_tokens=usage_data.get("prompt_tokens", 0),
            completion_tokens=usage_data.get("completion_tokens", 0),
            total_tokens=usage_data.get("total_tokens", 0),
        )

        jp_data = data.get("jouleplan", {})
        routing = JoulePlanRouting(
            routed_model=jp_data.get("routed_model", ""),
            reasoning_effort=jp_data.get("reasoning_effort", "none"),
            estimated_energy_j=jp_data.get("estimated_energy_j", 0.0),
            latency_s=jp_data.get("latency_s", 0.0),
            request_number=jp_data.get("request_number", 0),
        )

        return cls(
            id=data.get("id", ""),
            object=data.get("object", "chat.completion"),
            created=data.get("created", 0),
            model=data.get("model", ""),
            choices=choices,
            usage=usage,
            routing=routing,
        )

    def __repr__(self) -> str:
        preview = self.text[:60] + "..." if len(self.text) > 60 else self.text
        return (
            f"JoulePlanResponse(model='{self.model}', "
            f"energy={self.energy_j:.4f}J, "
            f"tokens={self.usage.total_tokens}, "
            f"text='{preview}')"
        )


# ── OpenAI-compatible interface ───────────────────────────────────────────────

class ChatCompletions:
    """OpenAI-compatible chat.completions interface."""

    def __init__(self, client: "JoulePlan") -> None:
        self._client = client

    def create(
        self,
        *,
        model: str = "auto",
        messages: list[dict[str, str]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> JoulePlanResponse:
        """Create a chat completion (OpenAI-compatible)."""
        return self._client._request(
            model=model,
            messages=messages or [],
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop,
        )


class Chat:
    """Namespace for chat.completions (OpenAI-compatible)."""

    def __init__(self, client: "JoulePlan") -> None:
        self.completions = ChatCompletions(client)


# ── Main client ───────────────────────────────────────────────────────────────

class JoulePlan:
    """JoulePlan API client.

    Args:
        api_key: Your JoulePlan API key. Falls back to JOULEPLAN_API_KEY env var.
        base_url: API base URL. Defaults to https://api.jouleplan.ai or
                  JOULEPLAN_BASE_URL env var.
        timeout: Request timeout in seconds.

    Simple usage:
        client = JoulePlan()
        response = client.chat("What is 2+2?")
        print(response.text)        # "4"
        print(response.model)       # "qwen2.5-1.5b"
        print(response.energy_j)    # 0.015

    OpenAI drop-in:
        client = JoulePlan()
        response = client.chat.completions.create(
            model="auto",
            messages=[{"role": "user", "content": "Hello"}],
        )
        print(response.choices[0].message.content)
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int = 120,
    ) -> None:
        self.api_key = api_key or os.getenv("JOULEPLAN_API_KEY", "")
        self.base_url = (
            base_url
            or os.getenv("JOULEPLAN_BASE_URL", "https://api.jouleplan.ai")
        ).rstrip("/")
        self.timeout = timeout

        # OpenAI-compatible interface
        self.chat = Chat(self)

        if not self.api_key:
            raise ValueError(
                "No API key provided. Set JOULEPLAN_API_KEY or pass api_key=..."
            )

    def complete(
        self,
        prompt: str,
        *,
        model: str = "auto",
        system: str = "",
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> JoulePlanResponse:
        """Simple completion: one prompt in, one response out.

        Args:
            prompt: The user message.
            model: Model to use. "auto" lets JoulePlan pick the best one.
            system: Optional system prompt.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.

        Returns:
            JoulePlanResponse with .text, .model, .energy_j, etc.
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        return self._request(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    # Alias for even simpler usage
    def __call__(self, prompt: str, **kwargs: Any) -> JoulePlanResponse:
        """Shortcut: client('Hello') == client.complete('Hello')"""
        return self.complete(prompt, **kwargs)

    def models(self) -> list[dict[str, Any]]:
        """List available models."""
        url = f"{self.base_url}/v1/models"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        return data.get("data", [])

    def health(self) -> dict[str, Any]:
        """Check API health."""
        url = f"{self.base_url}/health"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def _request(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> JoulePlanResponse:
        """Send a chat completion request."""
        url = f"{self.base_url}/v1/chat/completions"

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if stop:
            payload["stop"] = stop

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
            return JoulePlanResponse.from_dict(data)
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"JoulePlan API error {exc.code}: {error_body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Cannot reach JoulePlan API at {self.base_url}: {exc.reason}"
            ) from exc

    def __repr__(self) -> str:
        return f"JoulePlan(base_url='{self.base_url}')"
