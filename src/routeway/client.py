"""Routeway facade: registry mutators, pin/use, complete/acomplete/astream."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx

from routeway.balancer import Balancer, key_env_names
from routeway.cache import Cache, cache_key, make_cache
from routeway.circuit import CircuitBreaker
from routeway.config import ConfigWatcher, discover_path, load_yaml
from routeway.decider import (
    Decision,
    apply_confidence_gate,
    decider_spec,
    parse_decision,
    trim_for_decider,
)
from routeway.evals import OnlineSampler
from routeway.exceptions import (
    AllAttemptsFailed,
    BudgetExceeded,
    ConfigError,
    NoCandidateError,
    ProviderError,
    RoutewayError,
)
from routeway.guardrails import OutputContext, make_pipeline
from routeway.ledger import SpendLedger
from routeway.observability import TraceEvent, TraceSession, make_sinks, maybe_payload
from routeway.providers.factory import ProviderSet
from routeway.registry import ModelRegistry
from routeway.routing import (
    RoutePlan,
    auto_candidates,
    build_fallback_chain,
    counts_toward_circuit,
    ensure_known,
    fallback_allowed,
    pick_goal_winner,
    pin_alias,
    resolve_override,
    same_tier_pool,
    should_continue_chain,
)
from routeway.rules import has_tools, match_fast_path, pool_for_tier
from routeway.types import (
    Attempt,
    Goal,
    Message,
    ModelSpec,
    ModelTier,
    Pricing,
    Response,
    RoutewayConfig,
    StreamDelta,
    Usage,
    as_messages,
)

DEFAULT_TIMEOUT_S = 30.0


class Routeway:
    def __init__(
        self,
        config: RoutewayConfig | None = None,
        *,
        path: str | Path | None = None,
        watch: bool = False,
        transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        on_budget: Callable[[dict[str, Any]], None] | None = None,
        redis_client: object | None = None,
        extra_guardrails: list[object] | None = None,
        decide: Callable[[list[Message]], Decision | None] | None = None,
        on_trace: Callable[[dict[str, Any]], None] | None = None,
        otlp_exporter: object | None = None,
        postgres_connection: object | None = None,
    ) -> None:
        self._path = Path(path) if path is not None else None
        self._registry = ModelRegistry(config)
        self._instance_default = self._registry.config.default_model
        self._use_overridden = False
        self._default_timeout = timeout
        self._sync_closed = False
        self._async_closed = False

        sync_transport = transport if isinstance(transport, httpx.BaseTransport) else None
        aio_transport = async_transport
        if aio_transport is None and isinstance(transport, httpx.AsyncBaseTransport):
            aio_transport = transport
        # MockTransport subclasses both; reuse it on each client.
        if sync_transport is None and isinstance(transport, httpx.BaseTransport):
            sync_transport = transport

        self._sync_http = httpx.Client(transport=sync_transport, timeout=timeout)
        self._async_http = httpx.AsyncClient(transport=aio_transport, timeout=timeout)
        self._providers = ProviderSet(self._async_http, self._sync_http)
        self._balancer = Balancer()
        self._circuit = CircuitBreaker()
        self._redis_client = redis_client
        self._cache: Cache = make_cache(self._registry.config.cache, redis_client=redis_client)
        self._ledger = SpendLedger()
        self._on_budget = on_budget
        self._extra_guardrails = list(extra_guardrails or [])
        self._guardrails = make_pipeline(
            self._registry.config.guardrails, extra=self._extra_guardrails
        )
        self._decide = decide
        self._on_trace = on_trace
        self._otlp_exporter = otlp_exporter
        self._postgres_connection = postgres_connection
        self._sink = make_sinks(
            self._registry.config.observability,
            on_trace=on_trace,
            otlp_exporter=otlp_exporter,
            postgres_connection=postgres_connection,
        )
        self._sampler = OnlineSampler(
            self._sink,
            sample_rate=self._registry.config.observability.eval_sample_rate,
        )
        self._watcher: ConfigWatcher | None = None
        if watch:
            if self._path is None:
                raise ConfigError("watch=True requires a config file path")
            self._watcher = ConfigWatcher(self._path, self.reload)
            self._watcher.start()

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        watch: bool = False,
        **kwargs: Any,
    ) -> Routeway:
        config_path = Path(path)
        return cls(load_yaml(config_path), path=config_path, watch=watch, **kwargs)

    @classmethod
    def from_config(cls, config: RoutewayConfig, **kwargs: Any) -> Routeway:
        return cls(config, **kwargs)

    @classmethod
    def discover(cls, *, watch: bool = False, **kwargs: Any) -> Routeway:
        found = discover_path()
        if found is None:
            if watch:
                raise ConfigError("watch=True requires a config file path")
            return cls(**kwargs)
        return cls.from_file(found, watch=watch, **kwargs)

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    @property
    def config(self) -> RoutewayConfig:
        return self._registry.config

    @property
    def ledger(self) -> SpendLedger:
        return self._ledger

    def add_model(
        self,
        alias: str,
        target: str,
        *,
        tier: ModelTier | str = ModelTier.LIGHT,
        weight: float = 1.0,
        fallback_to: list[str] | None = None,
        enabled: bool = True,
        context_window: int | None = None,
        timeout_ms: int | None = None,
        api_key_env: str | list[str] | None = None,
        base_url: str | None = None,
        pricing: Pricing | dict[str, float | None] | None = None,
        capabilities: list[str] | None = None,
    ) -> ModelSpec:
        return self._registry.add_model(
            alias,
            target,
            tier=tier,
            weight=weight,
            fallback_to=fallback_to,
            enabled=enabled,
            context_window=context_window,
            timeout_ms=timeout_ms,
            api_key_env=api_key_env,
            base_url=base_url,
            pricing=pricing,
            capabilities=capabilities,
        )

    def remove_model(self, alias: str) -> None:
        self._registry.remove_model(alias)
        if self._instance_default == alias:
            self._instance_default = "auto"

    def enable_model(self, alias: str) -> None:
        self._registry.enable_model(alias)

    def disable_model(self, alias: str) -> None:
        self._registry.disable_model(alias)

    def set_fallback(self, alias: str, fallback_to: list[str]) -> None:
        self._registry.set_fallback(alias, fallback_to)

    def use(self, alias: str) -> None:
        if alias != "auto":
            ensure_known(self._registry, alias)
        self._instance_default = alias
        self._use_overridden = True

    def pin(self, alias: str) -> Any:
        if alias != "auto":
            ensure_known(self._registry, alias)
        return pin_alias(alias)

    def resolve_model(self, call_model: str | None = None) -> str:
        value, _reason = resolve_override(call_model, self._instance_default)
        return value

    def reload(self) -> None:
        if self._path is None:
            raise ConfigError("no config file to reload")
        new = load_yaml(self._path)
        self._registry.replace(new)
        if self._use_overridden:
            if self._instance_default != "auto":
                try:
                    self._registry.get(self._instance_default)
                except Exception:
                    self._instance_default = new.default_model
                    self._use_overridden = False
        else:
            self._instance_default = new.default_model
        self._guardrails = make_pipeline(new.guardrails, extra=self._extra_guardrails)
        self._cache = make_cache(new.cache, redis_client=self._redis_client)
        self._sampler.close()
        self._sink.close()
        self._sink = make_sinks(
            new.observability,
            on_trace=self._on_trace,
            otlp_exporter=self._otlp_exporter,
            postgres_connection=self._postgres_connection,
        )
        self._sampler = OnlineSampler(
            self._sink, sample_rate=new.observability.eval_sample_rate
        )

    def add_guardrail(self, rail: object) -> None:
        self._extra_guardrails.append(rail)
        self._guardrails = make_pipeline(
            self._registry.config.guardrails, extra=self._extra_guardrails
        )

    def complete(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        model: str | None = None,
        goal: Goal | None = None,
        tags: dict[str, str] | None = None,
        max_cost_usd: float | None = None,
        allow_fallback: bool | None = None,
        fallback: list[str] | None = None,
        response_format: str | None = None,
        extra: dict[str, object] | None = None,
        schema: Any = None,
        cache: bool | None = None,
    ) -> Response:
        session = TraceSession()
        parsed = as_messages(list(messages))
        tag_map = tags or {}
        try:
            with session.span("input_guardrails"):
                parsed = self._guardrails.run_input(parsed)
            with session.span("cache"):
                cached = self._lookup_cache(
                    parsed,
                    model=model,
                    goal=goal,
                    tags=tag_map,
                    response_format=response_format,
                    extra=extra,
                    schema=schema,
                    allow_fallback=allow_fallback,
                    fallback=fallback,
                    cache=cache,
                )
            if cached is not None:
                self._record_trace(session, parsed, cached)
                return cached
            self._raise_if_hard_cap()
            with session.span("routing"):
                plan = self._plan(
                    parsed,
                    model=model,
                    goal=goal,
                    max_cost_usd=max_cost_usd,
                    allow_fallback=allow_fallback,
                    fallback=fallback,
                    response_format=response_format,
                    extra=extra,
                )
            self._charge_decider(plan, tag_map)
            with session.span("provider"):
                result = self._run_sync_chain(
                    plan.chain,
                    parsed,
                    primary_reason=plan.reason,
                    request_id=session.request_id,
                    tags=tag_map,
                    extra=extra,
                    response_format=response_format,
                    schema=schema,
                )
            if plan.confidence is not None:
                result = result.model_copy(update={"decider_confidence": plan.confidence})
            remembered = self._remember(
                parsed,
                result,
                model=model,
                goal=goal,
                extra=extra,
                response_format=response_format,
                schema=schema,
                allow_fallback=allow_fallback,
                fallback=fallback,
                cache=cache,
            )
            self._record_trace(session, parsed, remembered, plan=plan)
            return remembered
        except RoutewayError as exc:
            self._record_trace(session, parsed, None, error=exc, tags=tag_map)
            raise

    async def acomplete(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        model: str | None = None,
        goal: Goal | None = None,
        tags: dict[str, str] | None = None,
        max_cost_usd: float | None = None,
        allow_fallback: bool | None = None,
        fallback: list[str] | None = None,
        response_format: str | None = None,
        extra: dict[str, object] | None = None,
        schema: Any = None,
        cache: bool | None = None,
    ) -> Response:
        session = TraceSession()
        parsed = as_messages(list(messages))
        tag_map = tags or {}
        try:
            with session.span("input_guardrails"):
                parsed = self._guardrails.run_input(parsed)
            with session.span("cache"):
                cached = self._lookup_cache(
                    parsed,
                    model=model,
                    goal=goal,
                    tags=tag_map,
                    response_format=response_format,
                    extra=extra,
                    schema=schema,
                    allow_fallback=allow_fallback,
                    fallback=fallback,
                    cache=cache,
                )
            if cached is not None:
                self._record_trace(session, parsed, cached)
                return cached
            self._raise_if_hard_cap()
            with session.span("routing"):
                plan = await self._aplan(
                    parsed,
                    model=model,
                    goal=goal,
                    max_cost_usd=max_cost_usd,
                    allow_fallback=allow_fallback,
                    fallback=fallback,
                    response_format=response_format,
                    extra=extra,
                )
            self._charge_decider(plan, tag_map)
            with session.span("provider"):
                result = await self._run_async_chain(
                    plan.chain,
                    parsed,
                    primary_reason=plan.reason,
                    request_id=session.request_id,
                    tags=tag_map,
                    extra=extra,
                    response_format=response_format,
                    schema=schema,
                )
            if plan.confidence is not None:
                result = result.model_copy(update={"decider_confidence": plan.confidence})
            remembered = self._remember(
                parsed,
                result,
                model=model,
                goal=goal,
                extra=extra,
                response_format=response_format,
                schema=schema,
                allow_fallback=allow_fallback,
                fallback=fallback,
                cache=cache,
            )
            self._record_trace(session, parsed, remembered, plan=plan)
            return remembered
        except RoutewayError as exc:
            self._record_trace(session, parsed, None, error=exc, tags=tag_map)
            raise

    async def astream(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        model: str | None = None,
        goal: Goal | None = None,
        tags: dict[str, str] | None = None,
        max_cost_usd: float | None = None,
        allow_fallback: bool | None = None,
        fallback: list[str] | None = None,
        response_format: str | None = None,
        extra: dict[str, object] | None = None,
    ) -> AsyncIterator[StreamDelta]:
        session = TraceSession()
        parsed = as_messages(list(messages))
        tag_map = tags or {}
        pieces: list[str] = []
        try:
            with session.span("input_guardrails"):
                parsed = self._guardrails.run_input(parsed)
        except RoutewayError as exc:
            self._record_trace(session, parsed, None, error=exc, tags=tag_map)
            raise
        self._raise_if_hard_cap()
        with session.span("routing"):
            plan = await self._aplan(
                parsed,
                model=model,
                goal=goal,
                max_cost_usd=max_cost_usd,
                allow_fallback=allow_fallback,
                fallback=fallback,
                response_format=response_format,
                extra=extra,
            )
        self._charge_decider(plan, tag_map)
        reason = plan.reason
        chain = plan.chain
        request_id = session.request_id
        attempts: list[Attempt] = []
        last_error: ProviderError | None = None

        retry_on = self._registry.config.fallback.retry_on
        call_extra = self._provider_extra(extra, response_format)
        for index, spec in enumerate(chain):
            if not self._acquire_circuit(spec, chain[index:]):
                attempts.append(_circuit_open_attempt(spec))
                continue
            tried_keys: set[str] = set()
            try:
                while True:
                    bound, key = self._bind_key(spec, tried_keys)
                    if bound is None:
                        attempts.append(_exhausted_attempt(spec))
                        break
                    if key is not None:
                        tried_keys.add(key)
                    yielded = False
                    started = time.perf_counter()
                    self._balancer.acquire(spec.alias, key)
                    try:
                        async for delta in self._providers.for_spec(bound).astream(
                            bound,
                            parsed,
                            timeout=self._timeout(bound),
                            extra=call_extra,
                        ):
                            if delta.done:
                                assembled = "".join(pieces)
                                ctx = OutputContext(
                                    response_format=response_format,
                                    schema=None,
                                    tool_calls=list(delta.tool_calls),
                                )
                                try:
                                    assembled = self._guardrails.run_output(assembled, ctx)
                                except ProviderError as weak:
                                    if yielded:
                                        last_error = weak
                                        self._record_failure(spec, key, weak)
                                        failed = AllAttemptsFailed(
                                            str(weak), attempts=attempts
                                        )
                                        self._record_trace(
                                            session,
                                            parsed,
                                            None,
                                            error=failed,
                                            tags=tag_map,
                                            plan=plan,
                                        )
                                        raise failed from weak
                                    last_error = weak
                                    self._record_failure(spec, key, weak)
                                    attempts.append(
                                        _error_attempt(
                                            spec,
                                            weak,
                                            key,
                                            (time.perf_counter() - started) * 1000,
                                        )
                                    )
                                    if not should_continue_chain(weak, retry_on):
                                        failed = AllAttemptsFailed(
                                            str(weak), attempts=attempts
                                        )
                                        self._record_trace(
                                            session,
                                            parsed,
                                            None,
                                            error=failed,
                                            tags=tag_map,
                                            plan=plan,
                                        )
                                        raise failed from weak
                                    break
                                latency = (time.perf_counter() - started) * 1000
                                self._balancer.note_latency(spec.alias, key, latency)
                                self._circuit.note_success(spec.alias)
                                cost = _cost(spec, delta.usage)
                                if cost:
                                    self._ledger.record(
                                        cost, tags=tag_map, model_alias=spec.alias
                                    )
                                attempts.append(
                                    Attempt(
                                        model_alias=spec.alias,
                                        provider_model=delta.provider_model,
                                        success=True,
                                        latency_ms=latency,
                                        usage=delta.usage,
                                        cost_usd=cost,
                                        api_key_env=key,
                                    )
                                )
                                done = StreamDelta(
                                    text="",
                                    model_alias=spec.alias,
                                    provider_model=delta.provider_model,
                                    request_id=request_id,
                                    usage=delta.usage,
                                    cost_usd=cost,
                                    done=True,
                                    route_reason=reason,
                                    attempts=attempts,
                                    tool_calls=delta.tool_calls,
                                )
                                self._record_trace(
                                    session,
                                    parsed,
                                    Response(
                                        text=assembled,
                                        model_alias=spec.alias,
                                        provider_model=delta.provider_model,
                                        route_reason=reason,
                                        request_id=request_id,
                                        usage=delta.usage or Usage(),
                                        cost_usd=cost,
                                        attempts=attempts,
                                        tags=tag_map,
                                        decider_confidence=plan.confidence,
                                        tool_calls=delta.tool_calls,
                                        parsed=ctx.parsed,
                                    ),
                                    plan=plan,
                                )
                                yield done
                            else:
                                yielded = True
                                pieces.append(delta.text)
                                yield StreamDelta(
                                    text=delta.text,
                                    model_alias=spec.alias,
                                    provider_model=delta.provider_model,
                                    request_id=request_id,
                                    route_reason=reason,
                                )
                        else:
                            return
                    except ProviderError as exc:
                        last_error = exc
                        self._record_failure(spec, key, exc)
                        attempts.append(
                            Attempt(
                                model_alias=spec.alias,
                                success=False,
                                error=str(exc),
                                status_code=exc.status_code,
                                latency_ms=(time.perf_counter() - started) * 1000,
                                api_key_env=key,
                            )
                        )
                        if yielded or not should_continue_chain(exc, retry_on):
                            message = str(last_error) if last_error else "all candidates failed"
                            failed = AllAttemptsFailed(message, attempts=attempts)
                            self._record_trace(
                                session, parsed, None, error=failed, tags=tag_map, plan=plan
                            )
                            raise failed from exc
                        if _retry_next_key(exc, key):
                            continue
                        break
                    finally:
                        self._balancer.release(spec.alias, key)
            finally:
                self._circuit.release_probe(spec.alias)

        message = str(last_error) if last_error else "all candidates failed"
        failed = AllAttemptsFailed(message, attempts=attempts)
        self._record_trace(session, parsed, None, error=failed, tags=tag_map, plan=plan)
        raise failed

    def _record_trace(
        self,
        session: TraceSession,
        messages: list[Message],
        result: Response | None,
        *,
        error: BaseException | None = None,
        tags: dict[str, str] | None = None,
        plan: RoutePlan | None = None,
    ) -> None:
        capture = self._registry.config.observability.capture_payloads
        prompt = maybe_payload("\n".join(item.content for item in messages), capture=capture)
        text = result.text if result is not None else None
        if result is not None:
            recorded = result.attempts
        elif isinstance(error, AllAttemptsFailed):
            recorded = error.attempts
        else:
            recorded = []
        decider = plan.decider if plan is not None else None
        event = TraceEvent(
            request_id=result.request_id if result is not None else session.request_id,
            model_alias=result.model_alias if result is not None else None,
            provider_model=result.provider_model if result is not None else None,
            route_reason=result.route_reason if result is not None else None,
            cache_hit=bool(result.cache_hit) if result is not None else False,
            decider_confidence=result.decider_confidence if result is not None else None,
            input_tokens=result.usage.input_tokens if result is not None else None,
            output_tokens=result.usage.output_tokens if result is not None else None,
            cost_usd=result.cost_usd if result is not None else None,
            latency_ms=session.elapsed_ms(),
            error=str(error) if error is not None else None,
            error_class=type(error).__name__ if error is not None else None,
            tags=dict(result.tags if result is not None else tags or {}),
            attempts=[item.model_dump() for item in recorded],
            spans=list(session.spans),
            prompt=prompt,
            response=maybe_payload(text, capture=capture),
            decider_cost_usd=decider.cost_usd if decider is not None else None,
            decider_input_tokens=(
                decider.usage.input_tokens if decider is not None and decider.usage else None
            ),
            decider_output_tokens=(
                decider.usage.output_tokens if decider is not None and decider.usage else None
            ),
            decider_model=decider.model_alias if decider is not None else None,
        )
        try:
            self._sink.emit(event)
        except Exception:
            pass
        if result is not None and not result.cache_hit and error is None:
            try:
                self._sampler.maybe_sample(result)
            except Exception:
                pass

    def _plan(
        self,
        messages: list[Message],
        *,
        model: str | None,
        goal: Goal | None,
        max_cost_usd: float | None,
        allow_fallback: bool | None,
        response_format: str | None,
        fallback: list[str] | None = None,
        extra: dict[str, object] | None = None,
    ) -> RoutePlan:
        resolved, _reason = resolve_override(model, self._instance_default)
        decision = None
        if resolved == "auto" and not self._fast_path_skips_decider(
            messages,
            extra=extra,
            goal=goal,
            max_cost_usd=max_cost_usd,
            response_format=response_format,
        ):
            decision = self._decide_sync(messages)
        return self._finish_plan(
            messages,
            model=model,
            goal=goal,
            max_cost_usd=max_cost_usd,
            allow_fallback=allow_fallback,
            response_format=response_format,
            fallback=fallback,
            extra=extra,
            decision=decision,
        )

    async def _aplan(
        self,
        messages: list[Message],
        *,
        model: str | None,
        goal: Goal | None,
        max_cost_usd: float | None,
        allow_fallback: bool | None,
        response_format: str | None,
        fallback: list[str] | None = None,
        extra: dict[str, object] | None = None,
    ) -> RoutePlan:
        resolved, _reason = resolve_override(model, self._instance_default)
        decision: Decision | None = None
        if resolved == "auto" and not self._fast_path_skips_decider(
            messages,
            extra=extra,
            goal=goal,
            max_cost_usd=max_cost_usd,
            response_format=response_format,
        ):
            decision = await self._decide_async(messages)
        return self._finish_plan(
            messages,
            model=model,
            goal=goal,
            max_cost_usd=max_cost_usd,
            allow_fallback=allow_fallback,
            response_format=response_format,
            fallback=fallback,
            extra=extra,
            decision=decision,
        )

    def _fast_path_skips_decider(
        self,
        messages: list[Message],
        *,
        extra: dict[str, object] | None,
        goal: Goal | None,
        max_cost_usd: float | None,
        response_format: str | None,
    ) -> bool:
        try:
            candidates, _rejections = auto_candidates(
                self._registry,
                goal=goal or self._registry.config.default_goal,
                messages=messages,
                max_cost_usd=max_cost_usd,
                require_json=_wants_json(response_format),
                require_tools=has_tools(extra),
            )
        except NoCandidateError:
            return True
        return match_fast_path(candidates, messages, extra) is not None

    def _finish_plan(
        self,
        messages: list[Message],
        *,
        model: str | None,
        goal: Goal | None,
        max_cost_usd: float | None,
        allow_fallback: bool | None,
        response_format: str | None,
        fallback: list[str] | None,
        extra: dict[str, object] | None,
        decision: Decision | None,
    ) -> RoutePlan:
        resolved, reason = resolve_override(model, self._instance_default)
        effective_goal: Goal = goal or self._registry.config.default_goal
        confidence: float | None = None
        used_decision: Decision | None = None

        if resolved == "auto":
            candidates, _rejections = auto_candidates(
                self._registry,
                goal=effective_goal,
                messages=messages,
                max_cost_usd=max_cost_usd,
                require_json=_wants_json(response_format),
                require_tools=has_tools(extra),
            )
            pool, reason, confidence, used_decision = self._auto_pool(
                candidates,
                messages,
                extra=extra,
                goal=effective_goal,
                decision=decision,
            )
            spec = self._pick_healthy(pool)
        else:
            spec = ensure_known(self._registry, resolved)

        pinned = reason in {"call", "pinned", "env"}
        fallback_cfg = self._registry.config.fallback
        allow = fallback_allowed(
            fallback_cfg, pinned=pinned, allow_fallback=allow_fallback
        )
        chain = build_fallback_chain(
            self._registry,
            spec,
            per_call=fallback,
            allow=allow,
            max_retries=fallback_cfg.max_retries,
            escalate_weak_light_to_heavy=fallback_cfg.escalate_weak_light_to_heavy,
        )
        return RoutePlan(
            spec=spec,
            reason=reason,
            chain=chain,
            confidence=confidence,
            decider=used_decision,
        )

    def _auto_pool(
        self,
        candidates: list[ModelSpec],
        messages: list[Message],
        *,
        extra: dict[str, object] | None,
        goal: Goal,
        decision: Decision | None = None,
    ) -> tuple[list[ModelSpec], str, float | None, Decision | None]:
        fast = match_fast_path(candidates, messages, extra)
        if fast is not None:
            return pool_for_tier(candidates, fast.tier), fast.reason, None, None
        if decision is not None and decision.tier is not None:
            gated = apply_confidence_gate(
                decision, self._registry.config.decider.confidence_threshold
            )
            assert gated.tier is not None
            return (
                pool_for_tier(candidates, gated.tier),
                f"auto:decider:{gated.tier.value}",
                gated.confidence,
                decision,
            )
        winner = pick_goal_winner(candidates, goal)
        return same_tier_pool(candidates, winner), f"auto:{goal}", None, None

    def _pick_healthy(self, pool: list[ModelSpec]) -> ModelSpec:
        cb = self._registry.config.fallback.circuit_breaker
        healthy = [spec for spec in pool if not self._circuit.is_open(spec.alias, cb)]
        return self._balancer.pick_model(
            healthy or pool,
            self._registry.config.load_balancing.strategy,
        )

    def _decide_sync(self, messages: list[Message]) -> Decision | None:
        if self._decide is not None:
            return self._decide(messages)
        cfg = self._registry.config.decider
        spec = decider_spec(cfg, self._registry)
        if spec is None:
            return None
        trimmed = trim_for_decider(messages, cfg.max_input_tokens)
        try:
            result = self._providers.for_spec(spec).chat(
                spec,
                trimmed,
                timeout=self._timeout(spec),
                extra={"max_tokens": 64},
            )
        except ProviderError:
            return None
        return self._decision_from_chat(spec, result)

    async def _decide_async(self, messages: list[Message]) -> Decision | None:
        if self._decide is not None:
            return self._decide(messages)
        cfg = self._registry.config.decider
        spec = decider_spec(cfg, self._registry)
        if spec is None:
            return None
        trimmed = trim_for_decider(messages, cfg.max_input_tokens)
        try:
            result = await self._providers.for_spec(spec).achat(
                spec,
                trimmed,
                timeout=self._timeout(spec),
                extra={"max_tokens": 64},
            )
        except ProviderError:
            return None
        return self._decision_from_chat(spec, result)

    def _decision_from_chat(self, spec: ModelSpec, result: Any) -> Decision:
        parsed = parse_decision(result.text)
        return Decision(
            tier=parsed.tier,
            confidence=parsed.confidence,
            raw=parsed.raw,
            usage=result.usage,
            cost_usd=_cost(spec, result.usage),
            model_alias=spec.alias,
        )

    def _charge_decider(self, plan: RoutePlan, tags: dict[str, str]) -> None:
        if plan.decider is None:
            return
        self._ledger.record(
            plan.decider.cost_usd,
            tags={**tags, "feature": "decider"},
            model_alias=plan.decider.model_alias or "_decider",
        )

    def _provider_extra(
        self, extra: dict[str, object] | None, response_format: str | None
    ) -> dict[str, object] | None:
        body = dict(extra or {})
        if response_format and "response_format" not in body:
            kind = response_format.lower()
            if kind in {"json", "json_object", "json_schema"}:
                body["response_format"] = {"type": "json_object"}
        return body or None

    def _cache_key_for(
        self,
        messages: list[Message],
        *,
        model: str | None,
        goal: Goal | None,
        tags: dict[str, str],
        response_format: str | None,
        extra: dict[str, object] | None,
        schema: Any = None,
        allow_fallback: bool | None = None,
        fallback: list[str] | None = None,
    ) -> str:
        request_model, _reason = resolve_override(model, self._instance_default)
        effective_goal: Goal = goal or self._registry.config.default_goal
        return cache_key(
            tenant=tags.get("tenant", ""),
            messages=messages,
            request_model=request_model,
            goal=effective_goal,
            response_format=response_format,
            extra=extra,
            schema=schema,
            fingerprint=self._registry.fingerprint(),
            allow_fallback=allow_fallback,
            fallback=fallback,
        )

    def _lookup_cache(
        self,
        messages: list[Message],
        *,
        model: str | None,
        goal: Goal | None,
        tags: dict[str, str],
        response_format: str | None,
        extra: dict[str, object] | None,
        schema: Any = None,
        allow_fallback: bool | None = None,
        fallback: list[str] | None = None,
        cache: bool | None = None,
    ) -> Response | None:
        if cache is False:
            return None
        payload = self._cache.get(
            self._cache_key_for(
                messages,
                model=model,
                goal=goal,
                tags=tags,
                response_format=response_format,
                extra=extra,
                schema=schema,
                allow_fallback=allow_fallback,
                fallback=fallback,
            )
        )
        if payload is None:
            return None
        data = dict(payload)
        data["request_id"] = str(uuid.uuid4())
        data["cache_hit"] = True
        data["route_reason"] = "cache"
        data["tags"] = tags
        data["budget_state"] = "ok"
        return Response.model_validate(data)

    def _remember(
        self,
        messages: list[Message],
        result: Response,
        *,
        model: str | None,
        goal: Goal | None,
        extra: dict[str, object] | None,
        response_format: str | None,
        schema: Any = None,
        allow_fallback: bool | None = None,
        fallback: list[str] | None = None,
        cache: bool | None = None,
    ) -> Response:
        if cache is not False:
            self._cache.set(
                self._cache_key_for(
                    messages,
                    model=model,
                    goal=goal,
                    tags=result.tags,
                    response_format=response_format,
                    extra=extra,
                    schema=schema,
                    allow_fallback=allow_fallback,
                    fallback=fallback,
                ),
                result.model_dump(),
            )
        self._ledger.record(result.cost_usd, tags=result.tags, model_alias=result.model_alias)
        soft = self._registry.config.budget.soft_cap_usd
        if soft is not None and self._ledger.total >= soft:
            result = result.model_copy(update={"budget_state": "soft_exceeded"})
            if self._on_budget is not None:
                self._on_budget(self._ledger.snapshot())
        return result

    def _raise_if_hard_cap(self) -> None:
        cap = self._registry.config.budget.hard_cap_usd
        if cap is None:
            return
        total = self._ledger.total
        if total >= cap:
            raise BudgetExceeded(
                f"hard cap {cap} exceeded (spend {total:.6f})",
                total_usd=total,
                hard_cap_usd=cap,
            )

    def _bind_key(
        self, spec: ModelSpec, tried: set[str]
    ) -> tuple[ModelSpec | None, str | None]:
        names = key_env_names(spec)
        respect = self._registry.config.load_balancing.respect_rate_limits
        key = self._balancer.pick_key(spec, respect_rate_limits=respect)
        if not names:
            return spec, None
        if key is None or key in tried:
            return None, None
        return spec.model_copy(update={"api_key_env": key}), key

    def _note_rate_limit(
        self, spec: ModelSpec, key: str | None, exc: ProviderError
    ) -> None:
        if exc.status_code != 429:
            return
        if not self._registry.config.load_balancing.respect_rate_limits:
            return
        self._balancer.note_rate_limit(spec.alias, key, exc.retry_after_s)

    def _acquire_circuit(self, spec: ModelSpec, remaining: list[ModelSpec]) -> bool:
        cfg = self._registry.config.fallback.circuit_breaker
        force = all(self._circuit.is_open(item.alias, cfg) for item in remaining)
        return self._circuit.acquire(spec.alias, cfg, force=force)

    def _record_failure(self, spec: ModelSpec, key: str | None, exc: ProviderError) -> None:
        self._note_rate_limit(spec, key, exc)
        if counts_toward_circuit(exc):
            self._circuit.note_failure(spec.alias, self._registry.config.fallback.circuit_breaker)

    @contextmanager
    def _in_flight(self, alias: str, key: str | None) -> Iterator[None]:
        self._balancer.acquire(alias, key)
        try:
            yield
        finally:
            self._balancer.release(alias, key)

    def _success_response(
        self,
        *,
        result: Any,
        spec: ModelSpec,
        key: str | None,
        primary_reason: str,
        request_id: str,
        tags: dict[str, str],
        attempts: list[Attempt],
        text: str,
        parsed: Any,
        started_all: float,
        latency: float,
    ) -> Response:
        cost = _cost(spec, result.usage)
        attempts.append(
            Attempt(
                model_alias=spec.alias,
                provider_model=result.provider_model,
                success=True,
                latency_ms=latency,
                usage=result.usage,
                cost_usd=cost,
                api_key_env=key,
            )
        )
        return Response(
            text=text,
            model_alias=spec.alias,
            provider_model=result.provider_model,
            route_reason=primary_reason,
            request_id=request_id,
            usage=result.usage,
            cost_usd=cost,
            latency_ms=(time.perf_counter() - started_all) * 1000,
            attempts=attempts,
            tags=tags,
            parsed=parsed,
            tool_calls=list(result.tool_calls),
        )

    def _run_sync_chain(
        self,
        chain: list[ModelSpec],
        messages: list[Message],
        *,
        primary_reason: str,
        request_id: str,
        tags: dict[str, str],
        extra: dict[str, object] | None,
        response_format: str | None = None,
        schema: Any = None,
    ) -> Response:
        attempts: list[Attempt] = []
        started_all = time.perf_counter()
        last_error: ProviderError | None = None
        retry_on = self._registry.config.fallback.retry_on
        call_extra = self._provider_extra(extra, response_format)

        for index, spec in enumerate(chain):
            if not self._acquire_circuit(spec, chain[index:]):
                attempts.append(_circuit_open_attempt(spec))
                continue
            tried_keys: set[str] = set()
            stop_chain = False
            try:
                while True:
                    bound, key = self._bind_key(spec, tried_keys)
                    if bound is None:
                        attempts.append(_exhausted_attempt(spec))
                        break
                    if key is not None:
                        tried_keys.add(key)
                    started = time.perf_counter()
                    with self._in_flight(spec.alias, key):
                        try:
                            result = self._providers.for_spec(bound).chat(
                                bound,
                                messages,
                                timeout=self._timeout(bound),
                                extra=call_extra,
                            )
                        except ProviderError as exc:
                            last_error = exc
                            self._record_failure(spec, key, exc)
                            attempts.append(
                                _error_attempt(
                                    spec, exc, key, (time.perf_counter() - started) * 1000
                                )
                            )
                            if not should_continue_chain(exc, retry_on):
                                stop_chain = True
                                break
                            if _retry_next_key(exc, key):
                                continue
                            break
                        try:
                            ctx = OutputContext(
                                response_format=response_format,
                                schema=schema,
                                tool_calls=list(result.tool_calls),
                            )
                            text = self._guardrails.run_output(result.text, ctx)
                        except ProviderError as weak:
                            last_error = weak
                            self._record_failure(spec, key, weak)
                            attempts.append(
                                _error_attempt(
                                    spec, weak, key, (time.perf_counter() - started) * 1000
                                )
                            )
                            if not should_continue_chain(weak, retry_on):
                                stop_chain = True
                                break
                            break
                        latency = (time.perf_counter() - started) * 1000
                        self._balancer.note_latency(spec.alias, key, latency)
                        self._circuit.note_success(spec.alias)
                        return self._success_response(
                            result=result,
                            spec=spec,
                            key=key,
                            primary_reason=primary_reason,
                            request_id=request_id,
                            tags=tags,
                            attempts=attempts,
                            text=text,
                            parsed=ctx.parsed,
                            started_all=started_all,
                            latency=latency,
                        )
            finally:
                self._circuit.release_probe(spec.alias)
            if stop_chain:
                break

        message = str(last_error) if last_error else "all candidates failed"
        raise AllAttemptsFailed(message, attempts=attempts)

    async def _run_async_chain(
        self,
        chain: list[ModelSpec],
        messages: list[Message],
        *,
        primary_reason: str,
        request_id: str,
        tags: dict[str, str],
        extra: dict[str, object] | None,
        response_format: str | None = None,
        schema: Any = None,
    ) -> Response:
        attempts: list[Attempt] = []
        started_all = time.perf_counter()
        last_error: ProviderError | None = None
        retry_on = self._registry.config.fallback.retry_on
        call_extra = self._provider_extra(extra, response_format)

        for index, spec in enumerate(chain):
            if not self._acquire_circuit(spec, chain[index:]):
                attempts.append(_circuit_open_attempt(spec))
                continue
            tried_keys: set[str] = set()
            stop_chain = False
            try:
                while True:
                    bound, key = self._bind_key(spec, tried_keys)
                    if bound is None:
                        attempts.append(_exhausted_attempt(spec))
                        break
                    if key is not None:
                        tried_keys.add(key)
                    started = time.perf_counter()
                    self._balancer.acquire(spec.alias, key)
                    try:
                        result = await self._providers.for_spec(bound).achat(
                            bound,
                            messages,
                            timeout=self._timeout(bound),
                            extra=call_extra,
                        )
                    except ProviderError as exc:
                        last_error = exc
                        self._record_failure(spec, key, exc)
                        attempts.append(
                            _error_attempt(
                                spec, exc, key, (time.perf_counter() - started) * 1000
                            )
                        )
                        if not should_continue_chain(exc, retry_on):
                            stop_chain = True
                            break
                        if _retry_next_key(exc, key):
                            continue
                        break
                    else:
                        try:
                            ctx = OutputContext(
                                response_format=response_format,
                                schema=schema,
                                tool_calls=list(result.tool_calls),
                            )
                            text = self._guardrails.run_output(result.text, ctx)
                        except ProviderError as weak:
                            last_error = weak
                            self._record_failure(spec, key, weak)
                            attempts.append(
                                _error_attempt(
                                    spec, weak, key, (time.perf_counter() - started) * 1000
                                )
                            )
                            if not should_continue_chain(weak, retry_on):
                                stop_chain = True
                                break
                            break
                        latency = (time.perf_counter() - started) * 1000
                        self._balancer.note_latency(spec.alias, key, latency)
                        self._circuit.note_success(spec.alias)
                        return self._success_response(
                            result=result,
                            spec=spec,
                            key=key,
                            primary_reason=primary_reason,
                            request_id=request_id,
                            tags=tags,
                            attempts=attempts,
                            text=text,
                            parsed=ctx.parsed,
                            started_all=started_all,
                            latency=latency,
                        )
                    finally:
                        self._balancer.release(spec.alias, key)
            finally:
                self._circuit.release_probe(spec.alias)
            if stop_chain:
                break

        message = str(last_error) if last_error else "all candidates failed"
        raise AllAttemptsFailed(message, attempts=attempts)

    def ping(self, alias: str, *, timeout: float | None = None) -> None:
        spec = self._registry.get(alias)
        self._providers.for_spec(spec).ping(
            spec, timeout=timeout if timeout is not None else self._timeout(spec)
        )

    def _timeout(self, spec: ModelSpec) -> float:
        if spec.timeout_ms is not None:
            return spec.timeout_ms / 1000.0
        return self._default_timeout

    def flush_evals(self) -> None:
        self._sampler.flush()

    def close(self) -> None:
        if self._watcher is not None:
            self._watcher.stop()
            self._watcher = None
        if not self._sync_closed:
            self._sampler.flush()
            self._sampler.close()
            self._sink.close()
            self._sync_http.close()
            self._sync_closed = True

    async def aclose(self) -> None:
        self.close()
        if not self._async_closed:
            await self._async_http.aclose()
            self._async_closed = True

    def __enter__(self) -> Routeway:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> Routeway:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()


def _cost(spec: ModelSpec, usage: Usage | None) -> float | None:
    if spec.pricing is None or usage is None:
        return None
    return spec.pricing.estimate(usage.input_tokens, usage.output_tokens)


def _exhausted_attempt(spec: ModelSpec) -> Attempt:
    return Attempt(
        model_alias=spec.alias,
        success=False,
        error="no available API keys (missing or rate-limited)",
    )


def _circuit_open_attempt(spec: ModelSpec) -> Attempt:
    return Attempt(model_alias=spec.alias, success=False, error="circuit open")


def _error_attempt(
    spec: ModelSpec, exc: ProviderError, key: str | None, latency_ms: float
) -> Attempt:
    return Attempt(
        model_alias=spec.alias,
        success=False,
        error=str(exc),
        status_code=exc.status_code,
        latency_ms=latency_ms,
        api_key_env=key,
    )


def _retry_next_key(exc: ProviderError, key: str | None) -> bool:
    return exc.status_code == 429 and key is not None


def _wants_json(response_format: str | None) -> bool:
    if not response_format:
        return False
    return response_format.lower() in {"json", "json_object", "json_schema"}
