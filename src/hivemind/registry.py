"""Name -> class registries (Open/Closed: new rules need no edits elsewhere)."""

from __future__ import annotations

from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """A mapping from config names to component classes."""

    def __init__(self, kind: str) -> None:
        """Create an empty registry; ``kind`` is used in error messages."""
        self.kind = kind
        self._items: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        """Return a class decorator registering the class under ``name``."""

        def decorator(cls: type[T]) -> type[T]:
            if name in self._items:
                raise ValueError(f"{self.kind} '{name}' is already registered")
            self._items[name] = cls
            return cls

        return decorator

    def get(self, name: str) -> type[T]:
        """Look up a class, listing the valid names on failure."""
        try:
            return self._items[name]
        except KeyError:
            valid = ", ".join(sorted(self._items)) or "<none>"
            raise KeyError(
                f"unknown {self.kind} '{name}'; registered: {valid}"
            ) from None

    def names(self) -> list[str]:
        """Return the registered names."""
        return sorted(self._items)
