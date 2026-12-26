"""CAT-Surface sphere generation and registration parameters."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral


def _positive_integer(name: str, value: int, *, minimum: int = 1) -> None:
    """Reject floats, booleans, and out-of-range integer count parameters."""

    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class Surf2SphereParameters:
    """Parameters corresponding to the official ``CAT_Surf2Sphere`` CLI."""

    stop_at: int = 10
    verbose: bool = False

    def __post_init__(self) -> None:
        _positive_integer("stop_at", self.stop_at)

    @property
    def areal_iterations(self) -> int:
        """Return the official ``1000 * (stop_at - 5)`` area-smoothing iteration count."""

        return 1000 * max(0, self.stop_at - 5)


@dataclass(frozen=True)
class SurfWarpParameters:
    """Default parameters corresponding to ``CAT_SurfWarp.c`` in the pinned commit."""

    rotate: bool = True
    average: bool = True
    code: int = 1
    loop: int = 6
    regularization_type: int = 1
    curvature_types: tuple[int, int, int] = (5, 5, 2)
    mu_change: int = 4
    multires_levels: int = 0
    map_size: tuple[int, int] = (512, 256)
    resampled_triangles: int = 81920
    steps: int = 2
    runs: int = 2
    mu_rate: float = 1.25
    lambda_value: float = 0.0
    mu: float = 0.125
    lm_regularization: float = 1.0e-3
    curvature_fwhm: float = 5.0
    surface_fwhm: float = 0.0
    cycles: int = 3
    iterations: int = 3

    def __post_init__(self) -> None:
        for name in ("loop", "steps", "runs", "mu_change", "cycles", "iterations"):
            _positive_integer(name, getattr(self, name))
        _positive_integer("multires_levels", self.multires_levels, minimum=0)
        if len(self.map_size) != 2:
            raise ValueError("map_size must contain two integers (width, height)")
        for dimension in self.map_size:
            _positive_integer("map_size", dimension, minimum=2)
        if len(self.curvature_types) != 3:
            raise ValueError("curvature_types must contain three curvature types")
        for name in ("mu", "mu_rate", "lm_regularization", "curvature_fwhm"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a positive finite number")
        if self.code not in (0, 1, 2):
            raise ValueError("code must be 0, 1, or 2")
        if self.regularization_type not in (0, 1, 2):
            raise ValueError("regularization_type must be 0, 1, or 2")
        if not 1 <= self.loop <= 6:
            raise ValueError("loop must be between 1 and 6")
        if not 1 <= self.steps <= 3:
            raise ValueError("steps must be between 1 and 3")
        if self.runs < 1:
            raise ValueError("runs must be >= 1")
        if not 0 <= self.multires_levels <= 3:
            raise ValueError("multires_levels must be between 0 and 3")
        if min(self.map_size) <= 0:
            raise ValueError("map_size must contain positive integers")
        if self.cycles < 1 or self.iterations < 1:
            raise ValueError("cycles and iterations must be positive integers")
        fixed = {
            "code": 1,
            "regularization_type": 1,
            "multires_levels": 0,
            "resampled_triangles": 81920,
            "lambda_value": 0.0,
            "surface_fwhm": 0.0,
            "cycles": 3,
        }
        for name, supported in fixed.items():
            if getattr(self, name) != supported:
                raise ValueError(
                    f"Current implementation only supports {name}={supported}"
                )
        if self.steps > 2 or any(
            kind != 5 for kind in self.curvature_types[: self.steps]
        ):
            raise ValueError(
                "Current implementation supports one or two levels of type-5 curvature features"
            )

    def dartel_schedule(self) -> tuple[dict[str, float | int], ...]:
        """Generate the DARTEL parameter schedule according to the official loop rules."""

        mu = float(self.mu)
        lambda_value = float(self.lambda_value)
        schedule: list[dict[str, float | int]] = []
        for index in range(self.loop):
            schedule.append(
                {
                    "rtype": self.regularization_type,
                    "rparam0": 1.0,
                    "rparam1": 1.0,
                    "mu": mu,
                    "lambda": lambda_value,
                    "lambda_identity": lambda_value / 2.0,
                    "lmreg": self.lm_regularization,
                    "cycles": self.cycles,
                    "iterations": self.iterations,
                    "time_step": index,
                    "code": self.code,
                }
            )
            if (index + 1) % self.mu_change == 0:
                mu /= self.mu_rate
            lambda_value /= 5.0
        return tuple(schedule)
