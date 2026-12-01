from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

config = SO101FollowerConfig(
    port="/dev/tty.usbmodem5B901504741",
    id="my_so101_follower",
)

robot = SO101Follower(config)
robot.connect(calibrate=False)

try:
    current = robot.get_observation()
    print("Current positions:", current)

    robot.send_action({
        "shoulder_pan.pos": current["shoulder_pan.pos"] + 5.0
    })

    input("Press Enter to disconnect...")
finally:
    robot.disconnect()
