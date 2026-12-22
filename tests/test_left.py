from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from midas_hand_retargeter import MidasHandRetargeter, MidasRetargeterConfig
from midas_hand_retargeter.human import world_to_robot_landmarks
from midas_hand_retargeter.paths import default_mjcf_path, default_urdf_path
from midas_hand_retargeter.cli import _synthetic_open_hand_landmarks


def test_models_and_tip_mesh_paths():
    assert default_urdf_path().name == "midas_hand_urdf.urdf"
    assert default_mjcf_path().name == "midas_whole_hand.xml"
    assert default_mjcf_path(side="Left").name == "midas_left_hand.xml"
    cfg = MidasRetargeterConfig(side="left")
    assert cfg.resolved_urdf_path().name == "midas_left_hand.urdf"
    xml = ET.parse(cfg.to_dex_config_dict()["urdf_path"])
    assert len(xml.findall(".//mesh")) == 20
    for mesh in xml.findall(".//mesh"):
        p = Path(mesh.get("filename"))
        assert p.is_file() and p.parent.name == "meshes_left"
    with pytest.raises(ValueError):
        MidasRetargeterConfig(side="both")


def test_world_to_robot_reflection_and_crossover():
    w = np.random.default_rng(41).normal(size=(21, 3)).astype(np.float32)
    reflect = np.array([-1, 1, 1], dtype=np.float32)
    right = world_to_robot_landmarks(w, input_side="Right")
    left = world_to_robot_landmarks(w * reflect, input_side="Left", side="left")
    np.testing.assert_allclose(left, right * reflect, atol=1e-6)
    np.testing.assert_allclose(
        world_to_robot_landmarks(w, input_side="right", side="left"), left, atol=1e-6
    )


@pytest.mark.parametrize("mode", ["fixed_passive", "pip_dip_lookup"])
@pytest.mark.parametrize("corrections", [True, False])
def test_actual_solvers_match_and_neutral_is_independent(mode, corrections):
    right, left = (
        MidasHandRetargeter.create(
            side=side,
            coupling_mode=mode,
            thumb_postprocess=corrections,
            finger_postprocess=corrections,
        )
        for side in ("right", "left")
    )
    points = _synthetic_open_hand_landmarks()
    points[8] += [0.01, -0.02, -0.018]
    points[2, 2] += 0.014
    a = right.retarget_landmarks(points)
    b = left.retarget_landmarks(points * [-1, 1, 1])
    assert a.side == "right" and b.side == "left"
    np.testing.assert_allclose(a.hardware_motor_positions, b.hardware_motor_positions, atol=1e-5)
    np.testing.assert_allclose(a.ref_vectors * [-1, 1, 1], b.ref_vectors, atol=1e-6)
    left.calibrate_neutral_from_last_frame()
    assert left.neutral_joint_offsets and not right.neutral_joint_offsets


def test_horns_out_keeps_logical_motor_order():
    """Encoder directions are applied once, at the hardware boundary."""
    from midas_hand_retargeter.constants import HARDWARE_MOTOR_JOINT_NAMES
    solver = MidasHandRetargeter.create(side="left")
    values = np.linspace(-0.45, 0.8, len(solver.robot_joint_names))
    result = solver._make_result(values, np.zeros((8, 3)))
    expected = [result.active_joint_positions[n] for n in HARDWARE_MOTOR_JOINT_NAMES]
    np.testing.assert_allclose(result.hardware_motor_positions, expected)
    assert result.side == "left"
    xml = ET.parse(default_urdf_path(side="left"))
    for origin in xml.findall(".//visual/origin"):
        np.testing.assert_allclose(np.fromstring(origin.get("xyz"), sep=" "), 0)
