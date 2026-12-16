"""Groq structured-output client with local rate limits and telemetry accounting."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import logging
from queue import Empty, Queue
import threading
import time
from typing import Callable, TypeVar

from pydantic import BaseModel, ValidationError

from .config import Settings

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger(__name__)


class DailyLimitError(RuntimeError):
    """The account's daily allowance was exhausted."""


class LLMCallError(RuntimeError):
    """Safe, user-facing provider failure without request or secret contents."""

    def __init__(self, message: str, code: str = "provider_error", *, stage: str = "unknown",
                 error_type: str = "unknown", status_code: int | None = None, attempts: int = 0):
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.error_type = error_type
        self.status_code = status_code
        self.attempts = attempts


@dataclass(frozen=True)
class UsageSnapshot:
    input_tokens: int
    output_tokens: int
    cost_usd: float


def _inline_refs(value: object, definitions: dict[str, object]) -> object:
    if isinstance(value, list):
        return [_inline_refs(item, definitions) for item in value]
    if not isinstance(value, dict):
        return value
    ref = value.get("$ref")
    if ref and str(ref).startswith("#/$defs/"):
        name = str(ref).split("/")[-1]
        return _inline_refs(definitions[name], definitions)
    return {key: _inline_refs(item, definitions) for key, item in value.items() if key != "$defs"}


def strict_json_schema(model: type[BaseModel]) -> dict:
    schema = model.model_json_schema()
    definitions = schema.get("$defs", {})
    result = _inline_refs(schema, definitions)
    result.pop("title", None)
    return result


class RequestTokenLimiter:
    """Simple rolling 60-second reservation for request and token quotas."""

    def __init__(self, requests_per_minute: int, tokens_per_minute: int):
        self.rpm = max(1, requests_per_minute)
        self.tpm = max(1, tokens_per_minute)
        self.events: deque[tuple[float, int, int]] = deque()
        self.lock = threading.Lock()

    def _totals(self, now: float) -> tuple[int, int]:
        while self.events and now - self.events[0][0] >= 60:
            self.events.popleft()
        return sum(e[1] for e in self.events), sum(e[2] for e in self.events)

    def reserve(self, requests: int, tokens: int, deadline: float | None = None) -> None:
        if requests > self.rpm or tokens > self.tpm:
            raise LLMCallError("The estimated ticket exceeds the configured local rate limit.")
        while True:
            with self.lock:
                now = time.monotonic()
                used_requests, used_tokens = self._totals(now)
                if used_requests + requests <= self.rpm and used_tokens + tokens <= self.tpm:
                    self.events.append((now, requests, tokens))
                    return
                wait = max(0.05, self.events[0][0] + 60 - now) if self.events else 0.05
            if deadline is not None and time.monotonic() + wait >= deadline:
                raise LLMCallError("Rate limit wait exceeded the ticket time budget.")
            time.sleep(wait)


class GroqLLM:
    """Minimal Groq client; no developer-only data should ever be passed here."""

    def __init__(self, settings: Settings, client=None):
        if not settings.groq_api_key and client is None:
            raise ValueError("GROQ_API_KEY is not set. Add it to .env or the environment.")
        if client is None:
            try:
                from groq import Groq
            except ImportError as exc:
                raise RuntimeError("Install the Groq SDK with: python -m pip install -r requirements.txt") from exc
            client = Groq(api_key=settings.groq_api_key, timeout=settings.llm_timeout_seconds, max_retries=0)
        self.client = client
        self.settings = settings
        self.limiter = RequestTokenLimiter(settings.llm_rpm, settings.llm_tpm)
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        self.cache: dict[str, tuple[str, type[BaseModel]]] = {}

    def reserve_ticket(self, estimated_tokens: int) -> None:
        self.limiter.reserve(2, max(1, estimated_tokens))

    def usage_snapshot(self) -> UsageSnapshot:
        return UsageSnapshot(self.input_tokens, self.output_tokens, self.cost_usd)

    def _account(self, response) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", 0) or 0)
        # Groq's completion_tokens includes generated reasoning for GPT-OSS.
        self.input_tokens += prompt
        self.output_tokens += completion
        self.cost_usd += (prompt * self.settings.price_input_per_1m +
                          completion * self.settings.price_output_per_1m) / 1_000_000

    @staticmethod
    def _daily_limit(exc: Exception) -> bool:
        text = str(exc).casefold()
        return any(part in text for part in ("daily limit", "per day", "daily token", "daily request", "quota exceeded"))

    @staticmethod
    def _retryable(exc: Exception) -> bool:
        try:
            from groq import APIConnectionError, APIStatusError
            if isinstance(exc, APIConnectionError):
                return True
            if isinstance(exc, APIStatusError):
                return (exc.status_code == 429 or exc.status_code >= 500 or
                        GroqLLM._invalid_output_status(exc))
        except ImportError:
            pass
        return isinstance(exc, (TimeoutError, ValidationError, json.JSONDecodeError))

    @staticmethod
    def _invalid_output_status(exc: Exception) -> bool:
        """Recognize Groq's documented structured-output generation 400 safely."""
        if getattr(exc, "status_code", None) != 400:
            return False
        # Inspect provider text only for classification; never retain or emit it.
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            body = json.dumps(body)
        text = (str(body or "") + " " + str(exc)).casefold()
        return "generated json does not match the expected schema" in text or "failed_generation" in text

    @staticmethod
    def _create_before_deadline(client, request: dict, deadline: float | None):
        """Bound a blocking SDK call even if its transport timeout returns late."""
        if deadline is None:
            return client.chat.completions.create(**request)
        remaining = deadline - time.monotonic() - 0.05
        if remaining <= 0:
            raise TimeoutError("LLM deadline expired")
        result: Queue = Queue(maxsize=1)

        def invoke() -> None:
            try:
                result.put((True, client.chat.completions.create(**request)))
            except BaseException as exc:
                result.put((False, exc))

        threading.Thread(target=invoke, daemon=True, name="groq-request").start()
        try:
            succeeded, payload = result.get(timeout=remaining)
        except Empty as exc:
            raise TimeoutError("LLM deadline expired") from exc
        if not succeeded:
            raise payload
        if time.monotonic() >= deadline:
            raise TimeoutError("LLM deadline expired")
        return payload

    def complete(self, *, stage: str, system_prompt: str, user_prompt: str,
                 response_model: type[T], deadline: float | None = None,
                 response_repair: Callable[[object], object] | None = None) -> T:
        cache_key = hashlib.sha256((self.settings.model_name + "\0" + stage + "\0" +
                                    system_prompt + "\0" + user_prompt).encode("utf-8")).hexdigest()
        if self.settings.llm_cache and cache_key in self.cache:
            content, cached_model = self.cache[cache_key]
            return cached_model.model_validate_json(content)

        from groq import APIStatusError
        last_error: Exception | None = None
        attempts = 0
        for attempt in range(2):
            if attempt:
                retry_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 4 + 500)
                self.limiter.reserve(1, retry_tokens, deadline=deadline)
            timeout = self.settings.llm_timeout_seconds
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                timeout = min(timeout, remaining)
            try:
                attempts += 1
                client = self.client.with_options(timeout=timeout) if hasattr(self.client, "with_options") else self.client
                request = dict(
                    model=self.settings.model_name,
                    messages=[{"role": "system", "content": system_prompt},
                              {"role": "user", "content": user_prompt}],
                    temperature=0,
                    reasoning_effort="low",
                    reasoning_format="hidden",
                    response_format={"type": "json_schema", "json_schema": {
                        "name": response_model.__name__.lower(),
                        "strict": True,
                        "schema": strict_json_schema(response_model),
                    }},
                )
                # Groq can reject a generated structured response with HTTP 400 even
                # when the request schema is valid. Retry once as JSON, then enforce
                # the same response model locally before accepting any result.
                if attempt and last_error is not None and self._invalid_output_status(last_error):
                    request["response_format"] = {"type": "json_object"}
                response = self._create_before_deadline(client, request, deadline)
                self._account(response)
                content = response.choices[0].message.content
                if not content:
                    raise json.JSONDecodeError("empty structured response", "", 0)
                decoded = json.loads(content)
                try:
                    parsed = response_model.model_validate(decoded)
                except ValidationError as validation_error:
                    safe_errors = [
                        {"field": ".".join(str(part) for part in error.get("loc", ())) or "$",
                         "type": str(error.get("type", "validation_error"))}
                        for error in validation_error.errors(include_url=False)
                    ]
                    logger.warning("Structured response validation failed stage=%s errors=%s",
                                   stage, json.dumps(safe_errors, separators=(",", ":")))
                    if response_repair is None:
                        raise
                    decoded = response_repair(decoded)
                    parsed = response_model.model_validate(decoded)
                else:
                    if response_repair is not None:
                        decoded = response_repair(decoded)
                        parsed = response_model.model_validate(decoded)
                if self.settings.llm_cache:
                    self.cache[cache_key] = (parsed.model_dump_json(), response_model)
                return parsed
            except Exception as exc:
                if self._daily_limit(exc):
                    raise DailyLimitError("Groq daily limit reached; stop this run and try after the quota resets.") from None
                last_error = exc
                can_retry = attempt == 0 and self._retryable(exc)
                if deadline is not None and time.monotonic() + 0.25 >= deadline:
                    can_retry = False
                if not can_retry:
                    break
        # Do not include provider exception messages, which may contain request content.
        if last_error:
            status = getattr(last_error, "status_code", None)
            if status == 400:
                code = "provider_bad_request"
            elif status == 401:
                code = "provider_authentication_error"
            elif status == 403:
                code = "provider_permission_error"
            elif status == 429:
                code = "provider_rate_limit"
            elif isinstance(last_error, (ValidationError, json.JSONDecodeError)):
                code = "invalid_structured_response"
            elif "timeout" in type(last_error).__name__.casefold():
                code = "provider_timeout"
            elif "connection" in type(last_error).__name__.casefold():
                code = "provider_connection_error"
            elif status is not None and status >= 500:
                code = "provider_server_error"
            else:
                code = "provider_error"
            raise LLMCallError("Groq request failed or returned invalid structured data.", code,
                               stage=stage, error_type=type(last_error).__name__,
                               status_code=status, attempts=attempts) from None
        raise LLMCallError("Groq request exceeded the ticket time budget.", stage=stage,
                           attempts=attempts)
