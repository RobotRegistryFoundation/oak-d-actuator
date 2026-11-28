"""Actuator Protocol implementation for the OAK-D camera.

Exposed via the `robot_md_gateway.actuators` entry-point as name="oak-d".
Read-only sensor — exposes read_rgb / read_depth / perceive capabilities.
"""
from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any, Optional

from oak_d_actuator.camera import Camera
from oak_d_actuator.perception import find_red_blob, find_bowl_top

try:
    from robot_md_gateway.actuator import ActuatorOutcome as _BaseActuatorOutcome
except ImportError:  # pragma: no cover — fallback when gateway is not installed
    @dataclass
    class _BaseActuatorOutcome:  # type: ignore[no-redef]
        success: bool
        outcome_kind: str  # "executed" | "error"
        telemetry: dict = field(default_factory=dict)
        error_message: Optional[str] = None
        telemetry_path: Optional[Path] = None


@dataclass
class ActuatorOutcome(_BaseActuatorOutcome):
    """ActuatorOutcome inheriting from ``robot_md_gateway.actuator.ActuatorOutcome``
    when the gateway is installed so ``isinstance`` checks pass, falling back to
    an identical local dataclass when imported standalone.
    """

    @property
    def error(self) -> Optional[str]:
        return self.error_message


def _ok(telemetry: dict) -> ActuatorOutcome:
    return ActuatorOutcome(success=True, outcome_kind="executed", telemetry=telemetry)


def _fail(message: str) -> ActuatorOutcome:
    return ActuatorOutcome(success=False, outcome_kind="error", error_message=message)


_PERCEIVE_FNS = {"red_blob": find_red_blob, "bowl_top": find_bowl_top}


def _jsonify(obj: Any) -> Any:
    """Coerce tuples → lists recursively so telemetry is JSON-serializable.

    dataclasses.asdict preserves tuple types; the gateway emits telemetry over
    JSON where tuples must become lists. Normalize here once, at the edge.
    """
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    return obj


class OakDActuator:
    name = "oak-d"
    description = "OAK-D depth+RGB sensor as Actuator Protocol read-only sensor. RPN-000000000003."
    capabilities = ("read_rgb", "read_depth", "perceive")
    config_schema: dict = {}
    #: What robot-md-gateway reads about motion and stops. A camera moves
    #: nothing and has nothing to stop, and says so with two empty sets. From
    #: robot-md-gateway#35 on, an actuator that declares neither attribute is
    #: taken to be one that may move anything with no stop the gateway can
    #: send, and the gateway then refuses to be cleared (armed) while it is
    #: configured. Empty is a declaration; missing is not.
    motion_capabilities: frozenset[str] = frozenset()
    stop_capabilities: frozenset[str] = frozenset()

    def __init__(self, camera: Optional[Camera] = None) -> None:
        self._camera = camera
        self._owns_camera = camera is None
        self._lock = threading.Lock()

    def _ensure_camera(self) -> Camera:
        if self._camera is None:
            self._camera = Camera()
            self._owns_camera = True
        return self._camera

    def _drop_owned_camera(self) -> None:
        """Release and forget a lazily opened camera after a device error so
        the next invoke can re-open cleanly after a USB replug."""
        if self._owns_camera and self._camera is not None:
            cam, self._camera = self._camera, None
            try:
                cam.release()
            except Exception:
                pass

    def close(self) -> None:
        """Release the underlying camera handle. Idempotent."""
        with self._lock:
            cam, self._camera = self._camera, None
            if cam is not None:
                try:
                    cam.release()
                except Exception:
                    pass

    def execute(
        self,
        *,
        envelope: dict,
        manifest_path: Path,
        tier: str,
        config: dict,
    ) -> ActuatorOutcome:
        """The gateway's Actuator Protocol call (robot-md-gateway#28)."""
        tool_name = (envelope or {}).get("tool_name")
        tool_args = (envelope or {}).get("tool_args")
        if tool_args is None:
            tool_args = {}
        if not isinstance(tool_args, dict):
            return _fail(f"tool_args must be a dict, got {type(tool_args).__name__}")
        return self._dispatch(tool_name, tool_args)

    def _dispatch(self, tool_name: Optional[str], tool_args: dict[str, Any]) -> ActuatorOutcome:
        if tool_name == "read_rgb":
            with self._lock:
                try:
                    rgb = self._ensure_camera().read_rgb()
                except Exception as exc:
                    self._drop_owned_camera()
                    return _fail(f"read_rgb_error: {exc!r}")
            return _ok({"shape": list(rgb.shape), "dtype": str(rgb.dtype)})
        if tool_name == "read_depth":
            with self._lock:
                try:
                    depth = self._ensure_camera().read_depth()
                except Exception as exc:
                    self._drop_owned_camera()
                    return _fail(f"read_depth_error: {exc!r}")
            return _ok({"shape": list(depth.shape), "dtype": str(depth.dtype)})
        if tool_name == "perceive":
            query = tool_args.get("query")
            if query not in _PERCEIVE_FNS:
                return _fail(f"unknown query: {query!r}")
            with self._lock:
                try:
                    cam = self._ensure_camera()
                    rgb = cam.read_rgb()
                    depth = cam.read_depth()
                except Exception as exc:
                    self._drop_owned_camera()
                    return _fail(f"perception_error: {exc!r}")
            try:
                # Re-resolve through module so monkeypatching in tests works.
                from oak_d_actuator import actuator as _self_mod
                fn = {"red_blob": _self_mod.find_red_blob, "bowl_top": _self_mod.find_bowl_top}[query]
                result = fn(rgb, depth)
            except Exception as exc:
                return _fail(f"perception_error: {exc!r}")
            return _ok(_jsonify(dataclasses.asdict(result)))
        return _fail(f"unknown tool_name: {tool_name!r}")
