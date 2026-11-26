import sys, time
import numpy as np
from so101_adapter import create_robot, JOINTS

hold = float(sys.argv[1]) if len(sys.argv) > 1 else 60
a = create_robot()
try:
    a.connect()
    a._read()
    xyz = a.data.site_xpos[a.site] * 100
    print('Joint angles (SDK deg):', dict(zip(JOINTS, a.measured.round(1))))
    print(f'Model gripper tip (cm, from base origin): forward={xyz[0]:.1f} sideways={xyz[1]:.1f} height={xyz[2]:.1f}')
    print(f'Holding {hold:.0f}s; measure the real tip now. Ctrl-C to release.', flush=True)
    time.sleep(hold)
finally:
    a.close()
