import math
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MORSE = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F",
    "--.": "G", "....": "H", "..": "I", ".---": "J", "-.-": "K", ".-..": "L",
    "--": "M", "-.": "N", "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R",
    "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X",
    "-.--": "Y", "--..": "Z", "-----": "0", ".----": "1", "..---": "2",
    "...--": "3", "....-": "4", ".....": "5", "-....": "6", "--...": "7",
    "---..": "8", "----.": "9",
}

CLOSE_RATIO = 0.65
OPEN_RATIO = 0.80
MIN_BLINK = 0.05
DASH_MIN = 0.60
TOGGLE_HOLD = 2.0
LETTER_GAP = 1.20
WORD_GAP = 3.20
IDLE_SLEEP = 10.0
CALIBRATE_SECONDS = 3.0

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


class MorseDecoder:
    def setup(self):
        self.baseline = 0.30
        self.close_thr = self.baseline * CLOSE_RATIO
        self.open_thr = self.baseline * OPEN_RATIO
        self.samples = []
        self.eye_closed = False
        self.active = False
        self.closed_at = None
        self.opened_at = None
        self.last_activity = 0.0
        self.toggled = False
        self.symbols = ""
        self.text = ""
        self.letter_done = True
        self.word_done = True
        self.blink_count = 0
        self.history = []

    def add_sample(self, ear_value):
        self.samples.append(ear_value)

    def finish_calibration(self):
        if len(self.samples) >= 10:
            s = sorted(self.samples)
            self.baseline = s[int(len(s) * 0.85)]
        self.close_thr = self.baseline * CLOSE_RATIO
        self.open_thr = self.baseline * OPEN_RATIO
        self.samples = []

    def clear(self):
        self.symbols = ""
        self.text = ""
        self.letter_done = True
        self.word_done = True
        self.blink_count = 0
        self.history = []

    def update(self, ear_value, now):
        if self.opened_at is None:
            self.opened_at = now
        if self.eye_closed:
            if ear_value > self.open_thr:
                self.eye_closed = False
        else:
            if ear_value < self.close_thr:
                self.eye_closed = True
        is_closed = self.eye_closed

        if is_closed and self.closed_at is None:
            self.closed_at = now
        elif is_closed and self.closed_at is not None:
            if (now - self.closed_at) >= TOGGLE_HOLD and not self.toggled:
                self.toggled = True
                if self.active and self.symbols:
                    self.text += MORSE.get(self.symbols, "?")
                self.active = not self.active
                self.symbols = ""
                self.letter_done = True
                self.word_done = True
                self.last_activity = now
        elif (not is_closed) and self.closed_at is not None:
            length = now - self.closed_at
            self.closed_at = None
            self.opened_at = now
            if self.toggled:
                self.toggled = False
            elif length >= MIN_BLINK:
                self.blink_count += 1
                self.history.append(round(length, 2))
                self.history = self.history[-6:]
                if self.active:
                    self.symbols += "-" if length >= DASH_MIN else "."
                    self.letter_done = False
                    self.word_done = False
                    self.last_activity = now

        if self.active and self.closed_at is None:
            gap = now - self.opened_at
            if self.symbols and not self.letter_done and gap >= LETTER_GAP:
                self.text += MORSE.get(self.symbols, "?")
                self.symbols = ""
                self.letter_done = True
                self.last_activity = now
            if self.text and not self.word_done and gap >= WORD_GAP:
                self.text += " "
                self.word_done = True
            if (not self.symbols) and (now - self.last_activity) >= IDLE_SLEEP:
                self.active = False


def dist(a, b):
    return math.hypot(float(a.x) - float(b.x), float(a.y) - float(b.y))


def ear(lm, idx):
    p1, p2, p3, p4, p5, p6 = [lm[i] for i in idx]
    return (dist(p2, p6) + dist(p3, p5)) / (2.0 * dist(p1, p4))


def put(frame, text, y, color, scale=0.6):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    decoder = MorseDecoder()
    decoder.setup()
    cap = cv2.VideoCapture(0)
    t = 0
    calib_start = None
    calibrating = True
    fps = 0.0
    last_frame = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        t += 33
        res = detector.detect_for_video(img, t)
        now = time.time()
        dt = now - last_frame
        last_frame = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)
        value = None
        if res.face_landmarks:
            lm = res.face_landmarks[0]
            value = (ear(lm, LEFT_EYE) + ear(lm, RIGHT_EYE)) / 2

        if calibrating:
            if value is not None:
                if calib_start is None:
                    calib_start = now
                decoder.add_sample(value)
                left = CALIBRATE_SECONDS - (now - calib_start)
                if left <= 0:
                    decoder.finish_calibration()
                    calibrating = False
                put(frame, f"CALIBRATING {max(left, 0):.0f}s: look straight, eyes open", 30, (0, 165, 255))
            else:
                put(frame, "CALIBRATING: show your face to the camera", 30, (0, 165, 255))
        else:
            if value is not None:
                decoder.update(value, now)
            if decoder.active:
                put(frame, "LISTENING (hold eyes shut 2s = sleep)", 30, (0, 200, 0))
            else:
                put(frame, "SLEEPING (hold eyes shut 2s = start)", 30, (0, 0, 255))
            if value is not None:
                state = "CLOSED" if decoder.eye_closed else "open"
                put(frame, f"EAR {value:.2f} {state}   FPS {fps:.0f}", 60, (0, 255, 0), 0.7)
            else:
                put(frame, "No face found", 60, (0, 255, 0), 0.7)
            put(frame, f"Blinks: {decoder.blink_count}  last(s): {decoder.history}", 88, (255, 200, 0), 0.55)
            put(frame, "Symbols: " + decoder.symbols, 118, (0, 255, 255), 0.8)
            put(frame, "Text: " + decoder.text, 150, (255, 255, 0), 0.9)
        put(frame, "q=quit  c=clear  r=recalibrate", frame.shape[0] - 15, (255, 255, 255), 0.55)
        cv2.imshow("Blink Morse - press q", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            decoder.clear()
        if key == ord("r"):
            decoder.setup()
            calibrating = True
            calib_start = None
    cap.release()
    cv2.destroyAllWindows()
    print("Final text:", decoder.text)


main()
