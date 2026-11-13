"""Training environment, logging, and time limits; imports JAX only when called."""
from __future__ import annotations

import contextlib
import gc
import os
import signal
import platform
from importlib import metadata
from types import ModuleType
from typing import Any, TextIO


DEFAULT_TRAINING_PLATFORM = "cuda"
TRAINING_PLATFORM_ENV_VAR = "ACTA_TRAINING_PLATFORM"
ALLOWED_TRAINING_PLATFORMS = frozenset({"auto", "cpu", "cuda"})


class FoldTimeoutError(TimeoutError):
    """Raised when a fold exceeds its time budget."""
    pass


class TeeWriter:
    """File-like object that mirrors every write to several underlying streams."""

    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def isatty(self) -> bool:
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


@contextlib.contextmanager
def fold_time_limit(seconds: float):
    """Context manager that raises FoldTimeoutError via SIGALRM after seconds."""
    seconds = float(seconds)
    if seconds <= 0.0:
        yield
        return

    def _raise_timeout(signum, frame):
        del signum, frame
        raise FoldTimeoutError(f"Fold time budget of {seconds:.1f}s expired.")

    previous_handler = signal.signal(signal.SIGALRM, _raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)


def load_pbc_train_module() -> ModuleType:
    from src import train as backend
    return backend


def release_jax_caches() -> None:
    gc.collect()
    try:
        import jax
    except ImportError:
        return
    jax.clear_caches()


def _normalize_training_platform(value: Any) -> str:
    platform = str(DEFAULT_TRAINING_PLATFORM if value is None else value).strip().lower()
    if platform == "gpu":
        platform = "cuda"
    if platform not in ALLOWED_TRAINING_PLATFORMS:
        raise ValueError(
            "training_platform must be one of "
            f"{sorted(ALLOWED_TRAINING_PLATFORMS)}, got {value!r}."
        )
    return platform


def requested_training_platform() -> str:
    return _normalize_training_platform(os.environ.get(TRAINING_PLATFORM_ENV_VAR, DEFAULT_TRAINING_PLATFORM))


def _device_facts(devices: Any) -> list[dict[str, Any]]:
    facts = []
    for device in devices:
        facts.append(
            {
                "platform": str(getattr(device, "platform", "unknown")),
                "device_kind": str(getattr(device, "device_kind", "unknown")),
            }
        )
    return facts


def _cuda_backend_available(backend: str | None, devices: list[dict[str, Any]]) -> bool:
    if str(backend).lower() in {"cuda", "gpu"}:
        return True
    return any(str(device.get("platform", "")).lower() in {"cuda", "gpu"} for device in devices)


def training_environment_log_line(facts: dict[str, Any]) -> str:
    devices = facts.get("jax_devices") or []
    device_text = ", ".join(
        f"{device.get('platform', 'unknown')}:{device.get('device_kind', 'unknown')}"
        for device in devices
        if isinstance(device, dict)
    )
    return (
        "training_backend: "
        f"requested={facts.get('requested_training_platform')} "
        f"jax_platform={facts.get('jax_platform')} "
        f"JAX_PLATFORMS={facts.get('JAX_PLATFORMS')} "
        f"devices=[{device_text}]"
    )


def configure_training_environment() -> dict[str, Any]:
    """Select and configure the JAX training platform (cpu/cuda/auto) and return facts describing the resolved backend."""
    requested_platform = requested_training_platform()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.70")
    if requested_platform != "auto":
        os.environ["JAX_PLATFORMS"] = requested_platform

    packages = {}
    for name in ("jax", "jaxlib", "mujoco", "mujoco-mjx", "equinox", "optax", "numpy"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    facts = {
        "python": platform.python_version(),
        "packages": packages,
        "XLA_PYTHON_CLIENT_PREALLOCATE": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        "XLA_PYTHON_CLIENT_MEM_FRACTION": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
        "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS"),
        "requested_training_platform": requested_platform,
        "jax_platform": None,
        "jax_devices": [],
    }
    try:
        import jax

        facts["jax_platform"] = jax.default_backend()
        facts["jax_devices"] = _device_facts(jax.devices())
    except Exception as exc:
        facts["jax_platform_probe_error"] = str(exc)
        if requested_platform == "cuda":
            raise RuntimeError(
                "Qualitative training requires CUDA, but JAX could not initialize the CUDA backend. "
                "Launch from a shell/session with NVIDIA devices visible and the GPU JAX environment active, "
                "or explicitly set ACTA_TRAINING_PLATFORM=cpu for a deliberate CPU debug run."
            ) from exc
        return facts
    if requested_platform == "cuda" and not _cuda_backend_available(
        str(facts["jax_platform"]),
        list(facts["jax_devices"]),
    ):
        raise RuntimeError(
            "Qualitative training requires CUDA, but JAX selected "
            f"{facts['jax_platform']!r} with devices {facts['jax_devices']!r}. "
            "Launch from a shell/session with NVIDIA devices visible and the GPU JAX environment active, "
            "or explicitly set ACTA_TRAINING_PLATFORM=cpu for a deliberate CPU debug run."
        )
    return facts
