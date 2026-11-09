"""Camera preview process for teleop.py; streams landmarks as JSON lines."""

import json

from main import open_feed


def send_hand(position, pinch, roll, pitch):
    print(json.dumps([position, pinch, roll, pitch]), flush=True)


if __name__ == "__main__":
    open_feed(on_hand=send_hand)
