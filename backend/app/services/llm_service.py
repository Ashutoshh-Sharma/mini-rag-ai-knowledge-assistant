from dataclasses import dataclass
from typing import Any

import groq
from groq import Groq

from app.core.config import settings
from app.schemas.chat import CostEstimate, TokenUsage

# Published Groq per-1M token pricing (USD) verified from console.groq.com/docs/models.
# Models without published self-serve rates (e.g., enterprise Llama tiers) return None.
GROQ_PUBLISHED_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
}


class LLMServiceError(Exception):
    """Base error for Groq LLM generation failures."""


class LLMConfigurationError(LLMServiceError):
    """Raised when Groq API key or model configuration is missing or invalid."""


class LLMTimeoutError(LLMServiceError):
    """Raised when Groq LLM request exceeds configured timeout."""


class LLMRateLimitError(LLMServiceError):
    """Raised when Groq API rate limits are exceeded."""


class LLMProviderError(LLMServiceError):
    """Raised when Groq returns an upstream API error or empty response."""


@dataclass(frozen=True)
class LLMGenerationResult:
    """Structured output returned by GroqLLMService."""

    answer: str
    model: str
    token_usage: TokenUsage | None
    cost_estimate: CostEstimate | None


class GroqLLMService:
    """Generates grounded answers via the official Groq Python SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_completion_tokens: int | None = None,
        temperature: float | None = None,
        client: Any | None = None,
    ) -> None:
        self._api_key = (
            api_key if api_key is not None else settings.groq_api_key
        ).strip()
        self.model = (model or settings.groq_model).strip()
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else settings.groq_timeout_seconds
        )
        self.max_completion_tokens = (
            max_completion_tokens
            if max_completion_tokens is not None
            else settings.groq_max_completion_tokens
        )
        self.temperature = (
            temperature if temperature is not None else settings.groq_temperature
        )
        self._client = client

        if not self.model:
            raise LLMConfigurationError("GROQ_MODEL must be configured.")

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise LLMConfigurationError(
                "GROQ_API_KEY is missing. Configure a valid Groq API key."
            )
        self._client = Groq(api_key=self._api_key, timeout=self.timeout_seconds)
        return self._client

    def _sanitize_error_message(self, message: str) -> str:
        if self._api_key and self._api_key in message:
            return message.replace(self._api_key, "[REDACTED]")
        return message

    def _estimate_cost(self, usage: TokenUsage | None) -> CostEstimate | None:
        if usage is None:
            return None
        rates = GROQ_PUBLISHED_PRICING_PER_1M.get(self.model)
        if rates is None:
            return None

        input_rate, output_rate = rates
        input_cost = (usage.prompt_tokens / 1_000_000) * input_rate
        output_cost = (usage.completion_tokens / 1_000_000) * output_rate
        total_cost = input_cost + output_cost
        return CostEstimate(
            estimated_cost_usd=round(total_cost, 8),
            input_cost_usd=round(input_cost, 8),
            output_cost_usd=round(output_cost, 8),
            pricing_model=self.model,
            is_estimate=True,
            disclaimer=(
                f"Estimated USD cost based on Groq published rates "
                f"(${input_rate}/1M input, ${output_rate}/1M output)."
            ),
        )

    def generate(self, messages: list[dict[str, str]]) -> LLMGenerationResult:
        """Send grounded messages to Groq chat completions and extract usage."""
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_completion_tokens=self.max_completion_tokens,
                temperature=self.temperature,
            )
        except groq.AuthenticationError as exc:
            raise LLMConfigurationError(
                "Groq API authentication failed. Verify GROQ_API_KEY."
            ) from exc
        except groq.APITimeoutError as exc:
            raise LLMTimeoutError(
                "Groq LLM request timed out before completing."
            ) from exc
        except groq.RateLimitError as exc:
            raise LLMRateLimitError(
                "Groq API rate limit exceeded. Please try again shortly."
            ) from exc
        except groq.BadRequestError as exc:
            raise LLMProviderError(
                f"Groq rejected the completion request: {self._sanitize_error_message(str(exc))}"
            ) from exc
        except groq.APIError as exc:
            raise LLMProviderError(
                f"Groq API error occurred: {self._sanitize_error_message(str(exc))}"
            ) from exc
        except Exception as exc:
            raise LLMProviderError(
                f"Unexpected Groq failure: {self._sanitize_error_message(str(exc))}"
            ) from exc

        choices = list(getattr(response, "choices", None) or [])
        if not choices:
            raise LLMProviderError("Groq returned no completion choices.")

        message = getattr(choices[0], "message", None)
        content = (getattr(message, "content", None) or "").strip()
        if not content:
            raise LLMProviderError("Groq returned an empty answer.")

        raw_usage = getattr(response, "usage", None)
        token_usage: TokenUsage | None = None
        if raw_usage is not None:
            prompt_tokens = getattr(raw_usage, "prompt_tokens", None)
            completion_tokens = getattr(raw_usage, "completion_tokens", None)
            total_tokens = getattr(raw_usage, "total_tokens", None)
            if (
                isinstance(prompt_tokens, int)
                and isinstance(completion_tokens, int)
                and isinstance(total_tokens, int)
            ):
                token_usage = TokenUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    is_approximate=False,
                )

        return LLMGenerationResult(
            answer=content,
            model=getattr(response, "model", None) or self.model,
            token_usage=token_usage,
            cost_estimate=self._estimate_cost(token_usage),
        )


def get_llm_service() -> GroqLLMService:
    """Return the configured GroqLLMService instance."""
    return GroqLLMService()

