"""Thread-safe holder of the sessions shown side by side in the UI.

The service is the only stateful part of the web layer: it owns up to two
:class:`SimulationSession` objects that always sit at the same step, so the
left and right panels (e.g. baseline vs. improved) stay comparable. Using the
same seed gives both panels the same random numbers (CRN).
"""

from __future__ import annotations

import threading
from dataclasses import asdict
from typing import Any, Mapping

from hivemind.simulator import (
    SimulationSession,
    build_config,
    describe,
    nest_qualities,
)

MAX_PANELS = 2


class SimulationService:
    """Create, step and rewind the active sessions."""

    def __init__(self) -> None:
        """Start with no session."""
        self._lock = threading.Lock()
        self._sessions: list[SimulationSession] = []
        self._labels: list[str] = []

    @staticmethod
    def meta() -> dict[str, Any]:
        """Return the form description for the UI."""
        return describe()

    def reset(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Replace the sessions with new ones built from ``payload``.

        ``payload`` has ``common`` (shared values), ``preset`` and ``panels``,
        a list of ``{"algorithm": key, "params": {...}}``.
        """
        panels = payload.get("panels") or []
        if not 1 <= len(panels) <= MAX_PANELS:
            raise ValueError(f"cần 1 đến {MAX_PANELS} bảng thuật toán")
        common = payload.get("common") or {}
        preset = payload.get("preset", "evenly spaced")
        sessions = [
            SimulationSession(
                build_config(common, p.get("algorithm", ""), p.get("params"), preset)
            )
            for p in panels
        ]
        with self._lock:
            self._sessions = sessions
            self._labels = [p["algorithm"] for p in panels]
            return self._snapshot()

    def forward(self) -> dict[str, Any]:
        """Advance every session by one step."""
        with self._lock:
            self._require_sessions()
            for session in self._sessions:
                session.forward()
            return self._snapshot()

    def back(self) -> dict[str, Any]:
        """Move every session one step back."""
        with self._lock:
            self._require_sessions()
            for session in self._sessions:
                session.back()
            return self._snapshot()

    def _require_sessions(self) -> None:
        if not self._sessions:
            raise ValueError("chưa có mô phỏng; hãy bấm 'Áp dụng cấu hình'")

    def _snapshot(self) -> dict[str, Any]:
        return {
            "panels": [
                {
                    "algorithm": label,
                    "q_star": nest_qualities(session.config),
                    "optimal": session.population.env.optimal_action,
                    "frame": asdict(session.frame),
                    "finished": session.finished,
                    "can_go_back": session.can_go_back,
                    "max_steps": session.max_steps,
                }
                for label, session in zip(self._labels, self._sessions)
            ]
        }
