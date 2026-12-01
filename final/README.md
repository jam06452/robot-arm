# final

Teleoperation of an SO-101 arm from webcam hand tracking.

`pip install -r requirements.txt` 
Copy `so101.example.json` to `so101.local.json` and set your serial port.

Drive the arm with your hand (camera + arm):

```
SO101_CONFIG=so101.local.json python3 teleop_3d.py
```
