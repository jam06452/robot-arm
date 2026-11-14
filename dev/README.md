# Development tools (not required on the robot computer)

Run from the repository root:

```sh
PYTHONPATH=final python3 -m unittest discover -s dev/tests -v
PYTHONPATH=final mjpython dev/teleop_3d.py --adapter mujoco_adapter:create_robot
```

The original simulator model and assets are preserved in `robotstudio_so101/`.
The hardware runtime uses a smaller kinematics-only copy. The previous runtime
README is kept here for reference; its old installation commands are superseded
by `final/README.md`.


## Hand-tracked pickup

The default simulator scene includes the small table object from
`training/assets/table/`, placed 34 cm in front of the arm. It is a free body
with mass and contact friction, using the training scene's scale and orientation.
The green square beside it is a placement marker, not a collision surface.

Use the simulator command above. Move your hand to bring the open gripper around
the object, tilt/twist to align the jaws, close your fist, then raise your hand.
Press `r` in the tracking window to reset the hand reference; this does not reset
the object. Restart the simulator to restore the object's starting position.

The spool uses three cylindrical colliders matching its two discs and central
pole. The visual mesh has no collision hull, so the jaws can enter the gap
between the discs and grasp the pole.
