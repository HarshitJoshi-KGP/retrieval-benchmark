"""Unit tests for the generic Registry."""

import pytest

from retrieval_benchmark.core.exceptions import ConfigurationError
from retrieval_benchmark.core.registry import Registry


def test_register_and_get():
    reg: Registry[str] = Registry("test")
    reg.register_instance("foo", "bar")
    assert reg.get("foo") == "bar"
    assert "foo" in reg
    assert len(reg) == 1


def test_decorator_registration():
    reg: Registry[type] = Registry("cls")

    @reg.register("mycls")
    class MyCls:
        pass

    assert reg.get("mycls") is MyCls


def test_duplicate_raises():
    reg: Registry[str] = Registry("dup")
    reg.register_instance("a", "1")
    with pytest.raises(ConfigurationError):
        reg.register_instance("a", "2")


def test_missing_raises_with_available():
    reg: Registry[str] = Registry("miss")
    reg.register_instance("x", "1")
    with pytest.raises(ConfigurationError, match="Available"):
        reg.get("nonexistent")
