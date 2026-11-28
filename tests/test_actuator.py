"""Unit tests for the Actuator Protocol entry-point class."""
from __future__ import annotations
from unittest.mock import MagicMock
import json

import numpy as np
import pytest


def _inv(tool_name, tool_args):
    """Keyword args exactly as robot-md-gateway passes them."""
    return {
        "envelope": {"msg_id": "t", "tool_name": tool_name, "tool_args": tool_args},
        "manifest_path": None,
        "tier": "read",
        "config": {},
    }


def test_actuator_capabilities_include_perceive():
    from oak_d_actuator.actuator import OakDActuator
    a = OakDActuator(camera=MagicMock())
    assert "perceive" in a.capabilities
    assert "read_rgb" in a.capabilities
    assert "read_depth" in a.capabilities


def test_actuator_perceive_red_blob_on_zero_frame_returns_not_found():
    from oak_d_actuator.actuator import OakDActuator
    cam = MagicMock()
    cam.read_rgb.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    cam.read_depth.return_value = np.zeros((480, 640), dtype=np.uint16)
    a = OakDActuator(camera=cam)
    outcome = a.execute(**_inv("perceive", {"query": "red_blob"}))
    assert outcome.success is True
    assert outcome.telemetry["found"] is False


def test_actuator_perceive_rejects_unknown_query():
    from oak_d_actuator.actuator import OakDActuator
    a = OakDActuator(camera=MagicMock())
    outcome = a.execute(**_inv("perceive", {"query": "bogus"}))
    assert outcome.success is False
    assert "unknown query" in (outcome.error or "")


def test_actuator_read_rgb_returns_shape_only_not_pixels():
    from oak_d_actuator.actuator import OakDActuator
    cam = MagicMock()
    cam.read_rgb.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    a = OakDActuator(camera=cam)
    outcome = a.execute(**_inv("read_rgb", {}))
    assert outcome.success is True
    assert outcome.telemetry["shape"] == [480, 640, 3]
    assert outcome.telemetry["dtype"] == "uint8"
    assert "pixels" not in outcome.telemetry


def test_actuator_unknown_tool_name():
    from oak_d_actuator.actuator import OakDActuator
    a = OakDActuator(camera=MagicMock())
    outcome = a.execute(**_inv("nope", {}))
    assert outcome.success is False
    assert "unknown tool_name" in (outcome.error or "")


def test_actuator_perceive_red_blob_routes_to_perception_fn(monkeypatch):
    """Patch find_red_blob to verify the actuator wires rgb+depth into it."""
    from oak_d_actuator import actuator as mod
    from oak_d_actuator.perception import BlobResult
    cam = MagicMock()
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    depth = np.zeros((100, 100), dtype=np.uint16)
    cam.read_rgb.return_value = rgb
    cam.read_depth.return_value = depth
    a = mod.OakDActuator(camera=cam)
    sentinel = BlobResult(
        found=True,
        centroid_px=(50, 50),
        bbox_px=(10, 20, 60, 80),
        pixel_count=999,
        provenance={"x": 1},
    )
    monkeypatch.setattr(mod, "find_red_blob", lambda r, d: sentinel)
    outcome = a.execute(**_inv("perceive", {"query": "red_blob"}))
    assert outcome.success is True
    assert outcome.telemetry["found"] is True
    assert outcome.telemetry["centroid_px"] == [50, 50]
    assert outcome.telemetry["pixel_count"] == 999
    assert outcome.telemetry["provenance"] == {"x": 1}
    assert outcome.telemetry["bbox_px"] == [10, 20, 60, 80]


def test_jsonify_coerces_tuples_recursively():
    from oak_d_actuator.actuator import _jsonify
    assert _jsonify((1, 2)) == [1, 2]
    assert _jsonify({"a": (3, 4), "b": [5, (6, 7)]}) == {"a": [3, 4], "b": [5, [6, 7]]}
    assert _jsonify(None) is None
    assert _jsonify(42) == 42


def test_actuator_perceive_telemetry_is_json_serializable():
    """Telemetry from perceive must round-trip through json.dumps; live BlobResult
    contains tuples that must be coerced to lists."""
    from oak_d_actuator.actuator import OakDActuator
    cam = MagicMock()
    cam.read_rgb.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    cam.read_depth.return_value = np.zeros((480, 640), dtype=np.uint16)
    a = OakDActuator(camera=cam)
    out = a.execute(**_inv("perceive", {"query": "red_blob"}))
    assert out.success is True
    # Round-trip through json.dumps — raises TypeError if any non-JSON-safe type leaks.
    serialized = json.dumps(out.telemetry)
    restored = json.loads(serialized)
    assert restored == out.telemetry


def test_actuator_entry_point_registration():
    from importlib.metadata import entry_points
    eps = list(entry_points(group="robot_md_gateway.actuators"))
    names = [ep.name for ep in eps]
    assert "oak-d" in names, f"oak-d entry-point missing; got {names}"
    target = next(ep for ep in eps if ep.name == "oak-d").load()
    assert target.__name__ == "OakDActuator"


def test_top_level_exports_include_actuator_and_perception():
    import oak_d_actuator
    assert "OakDActuator" in oak_d_actuator.__all__
    assert "BlobResult" in oak_d_actuator.__all__
    assert "find_red_blob" in oak_d_actuator.__all__
    assert "find_bowl_top" in oak_d_actuator.__all__


def test_matches_the_gateway_actuator_protocol():
    """robot-md-gateway#28: execute() had drifted from the gateway's call
    shape and every invoke TypeError'd. Pin both the call signature and the
    outcome fields the gateway reads to the gateway's own definitions."""
    import dataclasses
    import inspect

    gw = pytest.importorskip("robot_md_gateway.actuator")
    from oak_d_actuator.actuator import ActuatorOutcome, OakDActuator

    want = inspect.signature(gw.Actuator.execute)
    got = inspect.signature(OakDActuator.execute)
    assert list(got.parameters) == list(want.parameters)
    assert all(
        p.kind is inspect.Parameter.KEYWORD_ONLY
        for name, p in got.parameters.items()
        if name != "self"
    )
    gw_fields = {f.name for f in dataclasses.fields(gw.ActuatorOutcome)}
    assert gw_fields <= {f.name for f in dataclasses.fields(ActuatorOutcome)}


def test_declares_that_it_moves_nothing_and_has_nothing_to_stop():
    """robot-md-gateway#35 reads `motion_capabilities` and `stop_capabilities`.
    An actuator with neither may move anything as far as the gateway knows,
    and the gateway then refuses to be cleared while it is configured: bob,
    with this camera beside its arm, could never be armed. Empty sets say a
    camera moves nothing; None or a missing attribute would not."""
    from oak_d_actuator.actuator import OakDActuator

    for declared in (OakDActuator, OakDActuator(camera=MagicMock())):
        assert declared.motion_capabilities == frozenset()
        assert isinstance(declared.motion_capabilities, frozenset)
        assert declared.stop_capabilities == frozenset()
        assert isinstance(declared.stop_capabilities, frozenset)


def test_a_gateway_with_this_camera_beside_an_arm_can_be_armed():
    """The gateway's clear, with this camera and an arm that declares its stop,
    as on bob. Needs robot-md-gateway#35 or later installed: without its
    safety routes there is no clear to check, and the test skips."""
    import types

    receiver = pytest.importorskip("robot_md_gateway.receiver")
    actuator_mod = pytest.importorskip("robot_md_gateway.actuator")
    safety = pytest.importorskip("robot_md_gateway.cert.safety")
    from fastapi.testclient import TestClient

    from oak_d_actuator.actuator import OakDActuator

    class Arm:
        name, description, config_schema = "so-arm101", "an arm that declares its stop", {}
        motion_capabilities = frozenset({"arm.move_to"})
        stop_capabilities = frozenset({"arm.estop"})

        def execute(self, *, envelope, manifest_path, tier, config):
            return actuator_mod.ActuatorOutcome(success=True, outcome_kind="executed")

    class NoKeys:
        def resolve_public_key_pem(self, kid):
            return None

    supervisor, commission = "s" * 43, "c" * 43
    held = safety.SafetyMonitor(state=safety.GatewayState.SAFE_STOP,
                                last_heartbeat_at=float("-inf"))
    app = receiver.make_app(
        resolver=NoKeys(), safety_monitor=held,
        actuators={"so-arm101": Arm(), "oak-d": OakDActuator(camera=MagicMock())},
        actuator_configs={},
        bearers={supervisor: types.SimpleNamespace(tier="read", caller_id="pendant",
                                                   role="supervisor"),
                 commission: types.SimpleNamespace(tier="commission", caller_id="operator",
                                                   role=None)},
    )
    if "/v1/safety/clear" not in {getattr(r, "path", None) for r in app.routes}:
        pytest.skip("this robot-md-gateway has no safety clear (robot-md-gateway#35)")
    with TestClient(app) as client:
        beat = client.post("/v1/safety/heartbeat",
                           headers={"Authorization": f"Bearer {supervisor}"})
        cleared = client.post("/v1/safety/clear",
                              headers={"Authorization": f"Bearer {commission}"})
    assert beat.status_code == 200, beat.text
    assert cleared.status_code == 200, cleared.text
    assert cleared.json()["state"] == "ready"


def test_outcome_is_instance_of_gateway_actuator_outcome():
    gw = pytest.importorskip("robot_md_gateway.actuator")
    from oak_d_actuator.actuator import OakDActuator

    a = OakDActuator(camera=MagicMock())
    out = a.execute(**_inv("nope", {}))
    assert isinstance(out, gw.ActuatorOutcome)
    assert out.error == out.error_message


def test_close_releases_camera_and_is_idempotent():
    from oak_d_actuator.actuator import OakDActuator

    cam = MagicMock()
    a = OakDActuator(camera=cam)
    a.close()
    a.close()
    cam.release.assert_called_once()


def test_find_red_blob_rejects_mismatched_rgb_depth_shapes():
    from oak_d_actuator.perception import find_red_blob

    rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
    depth = np.zeros((400, 640), dtype=np.uint16)
    with pytest.raises(ValueError, match="does not match depth shape"):
        find_red_blob(rgb, depth)
