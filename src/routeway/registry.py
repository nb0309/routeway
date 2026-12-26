"""Alias registry: add, remove, enable/disable, fallback lists, atomic replace."""

from __future__ import annotations

import hashlib
import json
import threading

from pydantic import ValidationError

from routeway.balancer import validate_strategy
from routeway.exceptions import ConfigError, UnknownModelError
from routeway.types import ModelSpec, ModelTier, Pricing, RoutewayConfig


class ModelRegistry:
    def __init__(self, config: RoutewayConfig | None = None) -> None:
        self._lock = threading.RLock()
        self._config = config or RoutewayConfig()

    @property
    def config(self) -> RoutewayConfig:
        with self._lock:
            return self._config

    def replace(self, config: RoutewayConfig) -> None:
        with self._lock:
            self._config = config

    def get(self, alias: str) -> ModelSpec:
        with self._lock:
            spec = self._config.models.get(alias)
            if spec is None:
                raise UnknownModelError(f"Unknown model alias {alias!r}")
            return spec

    def list_all(self) -> list[ModelSpec]:
        with self._lock:
            return list(self._config.models.values())

    def list_enabled(self) -> list[ModelSpec]:
        return [spec for spec in self.list_all() if spec.enabled]

    def fingerprint(self) -> str:
        with self._lock:
            config = self._config
            payload = {
                "default_model": config.default_model,
                "default_goal": config.default_goal,
                "cache": config.cache.model_dump(),
                "models": [
                    {
                        "alias": spec.alias,
                        "target": spec.target,
                        "enabled": spec.enabled,
                        "tier": spec.tier.value,
                        "base_url": spec.base_url,
                    }
                    for spec in sorted(config.models.values(), key=lambda item: item.alias)
                ],
            }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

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
        parsed_pricing: Pricing | None
        if isinstance(pricing, Pricing) or pricing is None:
            parsed_pricing = pricing
        else:
            parsed_pricing = Pricing.model_validate(pricing)
        spec = ModelSpec(
            alias=alias,
            target=target,
            tier=ModelTier(tier) if not isinstance(tier, ModelTier) else tier,
            weight=weight,
            fallback_to=list(fallback_to or []),
            enabled=enabled,
            context_window=context_window,
            timeout_ms=timeout_ms,
            api_key_env=api_key_env,
            base_url=base_url,
            pricing=parsed_pricing,
            capabilities=capabilities or ["chat"],
        )
        with self._lock:
            models = dict(self._config.models)
            models[alias] = spec
            self._config = self._rebuild(models)
        return spec

    def remove_model(self, alias: str) -> None:
        with self._lock:
            if alias not in self._config.models:
                raise UnknownModelError(f"Unknown model alias {alias!r}")
            models = {name: spec for name, spec in self._config.models.items() if name != alias}
            # Drop dangling fallback pointers so the next rebuild validates.
            cleaned: dict[str, ModelSpec] = {}
            remaining = set(models)
            for name, spec in models.items():
                cleaned[name] = spec.model_copy(
                    update={"fallback_to": [f for f in spec.fallback_to if f in remaining]}
                )
            default_model = self._config.default_model
            if default_model == alias:
                default_model = "auto"
            self._config = self._rebuild(cleaned, default_model=default_model)

    def enable_model(self, alias: str) -> None:
        self._set_enabled(alias, True)

    def disable_model(self, alias: str) -> None:
        self._set_enabled(alias, False)

    def set_fallback(self, alias: str, fallback_to: list[str]) -> None:
        with self._lock:
            spec = self._require(alias)
            models = dict(self._config.models)
            models[alias] = spec.model_copy(update={"fallback_to": list(fallback_to)})
            self._config = self._rebuild(models)

    def set_load_balancing(self, strategy: str) -> None:
        with self._lock:
            try:
                validated = validate_strategy(strategy)
            except ValueError as exc:
                raise ConfigError(str(exc)) from exc
            payload = self._config.model_dump()
            payload["load_balancing"] = {
                **payload.get("load_balancing", {}),
                "strategy": validated,
            }
            try:
                self._config = RoutewayConfig.model_validate(payload)
            except ValidationError as exc:
                raise ConfigError(str(exc)) from exc

    def set_default_model(self, alias: str) -> None:
        with self._lock:
            if alias != "auto":
                self._require(alias)
            self._config = self._rebuild(dict(self._config.models), default_model=alias)

    def resolve_fallback_chain(self, alias: str) -> list[str]:
        """Enabled, still-registered aliases after `alias`, in YAML order, no duplicates."""
        with self._lock:
            spec = self._require(alias)
            seen = {alias}
            chain: list[str] = []
            for name in spec.fallback_to:
                if name in seen:
                    continue
                seen.add(name)
                other = self._config.models.get(name)
                if other is None or not other.enabled:
                    continue
                chain.append(name)
            return chain

    def _set_enabled(self, alias: str, enabled: bool) -> None:
        with self._lock:
            spec = self._require(alias)
            models = dict(self._config.models)
            models[alias] = spec.model_copy(update={"enabled": enabled})
            self._config = self._rebuild(models)

    def _require(self, alias: str) -> ModelSpec:
        spec = self._config.models.get(alias)
        if spec is None:
            raise UnknownModelError(f"Unknown model alias {alias!r}")
        return spec

    def _rebuild(
        self,
        models: dict[str, ModelSpec],
        *,
        default_model: str | None = None,
    ) -> RoutewayConfig:
        payload = self._config.model_dump()
        payload["models"] = {name: spec.model_dump() for name, spec in models.items()}
        if default_model is not None:
            payload["default_model"] = default_model
        try:
            return RoutewayConfig.model_validate(payload)
        except ValidationError as exc:
            raise ConfigError(str(exc)) from exc
