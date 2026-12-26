from __future__ import annotations

import pytest

from routeway import Routeway, UnknownModelError
from routeway.types import RoutewayConfig


def test_nested_pin_restores_outer(example_config: RoutewayConfig) -> None:
    rw = Routeway(example_config)
    try:
        with rw.pin("glm-heavy"):
            assert rw.resolve_model() == "glm-heavy"
            with rw.pin("llama-light"):
                assert rw.resolve_model() == "llama-light"
            assert rw.resolve_model() == "glm-heavy"
        assert rw.resolve_model() == "auto"
    finally:
        rw.close()


def test_pin_unknown_raises(example_config: RoutewayConfig) -> None:
    rw = Routeway(example_config)
    try:
        with pytest.raises(UnknownModelError, match="Unknown"):
            rw.pin("nope")
    finally:
        rw.close()
