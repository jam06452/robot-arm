"""Render the Warp trainer's overhead and oblique cameras locally with MuJoCo CPU rendering."""
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / 'camera_preview_local.png'
SIZE = 512

model = mujoco.MjModel.from_xml_path(str(ROOT / 'assets/robot_table.xml'))
model.vis.global_.offwidth = SIZE
model.vis.global_.offheight = SIZE
data = mujoco.MjData(model)

# Match the trainer's initial robot pose and place the object in the workspace.
joints = model.actuator_trnid[:, 0]
qadr = model.jnt_qposadr[joints]
pose = np.array([-1.5, -.5, .5, .5, 0., 1.])
data.qpos[qadr] = pose
data.ctrl[:] = pose
object_q = model.joint('table_free').qposadr[0]
data.qpos[object_q:object_q + 7] = [.25, 0., .001, 1., 0., 0., 0.]
mujoco.mj_forward(model, data)

renderer = mujoco.Renderer(model, height=SIZE, width=SIZE)
panels = []
for name in ('overhead', 'oblique'):
    renderer.update_scene(data, camera=name)
    panels.append(Image.fromarray(renderer.render()))
renderer.close()

canvas = Image.new('RGB', (SIZE * 2, SIZE + 32), 'white')
draw = ImageDraw.Draw(canvas)
for i, (name, panel) in enumerate(zip(('Overhead', 'Oblique'), panels)):
    canvas.paste(panel, (i * SIZE, 32))
    draw.text((i * SIZE + 8, 8), name, fill='black')
canvas.save(OUTPUT)
print(OUTPUT)
