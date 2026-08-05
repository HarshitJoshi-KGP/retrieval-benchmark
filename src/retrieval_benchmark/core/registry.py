"""Generic type-safe registry for datasets, models, metrics, retrievers, etc."""

from __future__ import annotations

from typing import Callable, Generic, Iterator, TypeVar

from retrieval_benchmark.core.exceptions import ConfigurationError

T = TypeVar("T")


class Registry(Generic[T]):
    """Simple name → object registry with decorator support.

    Example
    -------
    >>> model_registry = Registry[Embedder]("embedder")
    >>> @model_registry.register("bge-small")
    ... class BGESmall(Embedder):
    ...     ...
    >>> embedder_cls = model_registry.get("bge-small")
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._store: dict[str, T] = {}

    @property
    def name(self) -> str:
        return self._name

    def register(self, key: str) -> Callable[[T], T]:
        """Decorator to register an object under ``key``."""

        def decorator(obj: T) -> T:
            if key in self._store:
                raise ConfigurationError(
                    f"Duplicate registration in '{self._name}' registry: '{key}'",
                    details={"existing": str(self._store[key]), "new": str(obj)},
                )
            self._store[key] = obj
            return obj

        return decorator

    def register_instance(self, key: str, obj: T) -> None:
        """Imperatively register an already-constructed object."""
        if key in self._store:
            raise ConfigurationError(
                f"Duplicate registration in '{self._name}' registry: '{key}'"
            )
        self._store[key] = obj

    def get(self, key: str) -> T:
        """Retrieve a registered object by name."""
        try:
            return self._store[key]
        except KeyError as exc:
            available = ", ".join(sorted(self._store.keys())) or "(none)"
            raise ConfigurationError(
                f"Unknown {self._name} '{key}'. Available: {available}"
            ) from exc

    def contains(self, key: str) -> bool:
        return key in self._store

    def keys(self) -> list[str]:
        return sorted(self._store.keys())

    def items(self) -> Iterator[tuple[str, T]]:
        return iter(self._store.items())

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._store

    def __repr__(self) -> str:
        return f"Registry(name={self._name!r}, size={len(self._store)})"
