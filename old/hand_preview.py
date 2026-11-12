"""Camera preview process for teleop.py; streams landmarks as JSON lines."""

import json

from hand_controls import open_feed


def send_hand(position, closure, roll, pitch):
    print(json.dumps([position, closure, roll, pitch]), flush=True)


def send_command(command):
    print(json.dumps(command), flush=True)


if __name__ == "__main__":
    open_feed(on_hand=send_hand, on_command=send_command)
