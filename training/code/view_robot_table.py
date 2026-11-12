"""Simulate the SO-101 and table; control the arm with the Actuator sliders."""
from pathlib import Path

import mujoco
import mujoco.viewer

SCENE = Path(__file__).resolve().parent.parent / 'assets' / 'robot_table.xml'


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    for actuator_id in range(model.nu):
        joint_id = model.actuator_trnid[actuator_id, 0]
        data.ctrl[actuator_id] = data.qpos[model.jnt_qposadr[joint_id]]
    mujoco.mj_forward(model, data)
    # The standard viewer runs physics and provides pause, reset and speed controls.
    mujoco.viewer.launch(model=model, data=data)


if __name__ == "__main__":
    main()
