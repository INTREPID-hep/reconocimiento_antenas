import math


TIP_IDS = {
    "thumb": 4,
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20,
}

PIP_IDS = {
    "thumb": 3,
    "index": 6,
    "middle": 10,
    "ring": 14,
    "pinky": 18,
}

MCP_IDS = {
    "thumb": 2,
    "index": 5,
    "middle": 9,
    "ring": 13,
    "pinky": 17,
}


def _dist(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return math.sqrt(dx * dx + dy * dy)


class GestureClassifier(object):
    def classify(self, landmarks):
        if not landmarks or len(landmarks) < 21:
            return "unknown"

        wrist = landmarks[0]
        index_tip = landmarks[TIP_IDS["index"]]
        middle_tip = landmarks[TIP_IDS["middle"]]
        ring_tip = landmarks[TIP_IDS["ring"]]
        pinky_tip = landmarks[TIP_IDS["pinky"]]
        thumb_tip = landmarks[TIP_IDS["thumb"]]

        index_pip = landmarks[PIP_IDS["index"]]
        middle_pip = landmarks[PIP_IDS["middle"]]
        ring_pip = landmarks[PIP_IDS["ring"]]
        pinky_pip = landmarks[PIP_IDS["pinky"]]

        palm_size = max(_dist(wrist, landmarks[MCP_IDS["middle"]]), 1e-6)
        pinch_distance = _dist(thumb_tip, index_tip) / palm_size

        fingers_up = {
            "index": index_tip[1] < index_pip[1],
            "middle": middle_tip[1] < middle_pip[1],
            "ring": ring_tip[1] < ring_pip[1],
            "pinky": pinky_tip[1] < pinky_pip[1],
        }

        up_count = sum(1 for value in fingers_up.values() if value)

        if pinch_distance < 0.45:
            return "pinch"
        if up_count >= 4:
            return "open_palm"
        if up_count == 0:
            return "fist"
        if fingers_up["index"] and not fingers_up["middle"] and not fingers_up["ring"] and not fingers_up["pinky"]:
            return "pointing"
        return "unknown"
