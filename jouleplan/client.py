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
    """Routing metadata returned under the `jouleplan` key of every response.

    Surfaces the model and workflow JoulePlan picked, why, and how much the
    request cost vs. a naive (heavy-pipeline-on-every-call) baseline.
    """
    routed_model: str = ""
    routed_workflow: str = ""
    routed_workflow_display: str = ""
    workflow_executed: str = ""
    workflow_executable_inline: bool = True
    workflow_explain: str = ""
    num_llm_calls: int = 1
    reasoning_effort: str = "none"
    estimated_energy_j: float = 0.0
    estimated_energy_baseline_j: float = 0.0
    latency_s: float = 0.0
    request_number: int = 0

    @property
    def savings_pct(self) -> float:
        """How much cheaper this request was than the heavy-pipeline baseline.

        Returns a percentage in [0, 100]. 0 if the baseline figure isn't
        available (e.g. when calling a model JoulePlan can't compare).
        """
        b = self.estimated_energy_baseline_j
        if b <= 0:
            return 0.0
        return max(0.0, 100.0 * (1.0 - self.estimated_energy_j / b))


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

    @property
    def energy_baseline_j(self) -> float:
        """Estimated energy if every step had run on the heavy-pipeline baseline.

        Useful for showing 'how much you saved' on this specific request.
        """
        return self.routing.estimated_energy_baseline_j

    @property
    def savings_pct(self) -> float:
        """How much cheaper this request was than the heavy-pipeline baseline.

        Returns 0.0 if no baseline is available.
        """
        return self.routing.savings_pct

    @property
    def workflow(self) -> str:
        """Human-readable name of the workflow JoulePlan used (e.g. 'chain-of-thought')."""
        return self.routing.routed_workflow_display or self.routing.routed_workflow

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
            routed_workflow=jp_data.get("routed_workflow", ""),
            routed_workflow_display=jp_data.get("routed_workflow_display", ""),
            workflow_executed=jp_data.get("workflow_executed", ""),
            workflow_executable_inline=bool(jp_data.get("workflow_executable_inline", True)),
            workflow_explain=jp_data.get("workflow_explain", ""),
            num_llm_calls=int(jp_data.get("num_llm_calls", 1)),
            reasoning_effort=jp_data.get("reasoning_effort", "none"),
            estimated_energy_j=float(jp_data.get("estimated_energy_j", 0.0)),
            estimated_energy_baseline_j=float(jp_data.get("estimated_energy_baseline_j", 0.0)),
            latency_s=float(jp_data.get("latency_s", 0.0)),
            request_number=int(jp_data.get("request_number", 0)),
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
        savings = f", saved {self.savings_pct:.0f}%" if self.energy_baseline_j > 0 else ""
        return (
            f"JoulePlanResponse(model='{self.model}', "
            f"workflow='{self.workflow}', "
            f"energy={self.energy_j:.3f}J{savings}, "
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
        base_url: API base URL. Defaults to https://jouleplan.com or
                  JOULEPLAN_BASE_URL env var.
        timeout: Request timeout in seconds.

    Simple usage:
        client = JoulePlan()
        response = client.complete("What is 2+2?")
        print(response.text)              # "4"
        print(response.model)             # which model JoulePlan picked
        print(f"{response.savings_pct:.0f}% cheaper than baseline")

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
            or os.getenv("JOULEPLAN_BASE_URL", "https://jouleplan.com")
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
