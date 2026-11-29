# Blink Morse Decoder

Eye-blink to Morse code decoder using Python, OpenCV and MediaPipe.

*Status: work in progress.* This is an early prototype built for learning. It can decode blinks into letters, but accuracy is still being tuned.

## What it does

A camera watches your eyes. A quick blink is a Morse *dot, and a long blink is a **dash*. The program turns the pattern into letters.

## How it works

1. OpenCV reads video from the webcam.
2. MediaPipe Face Landmarker finds points around the eyes.
3. The Eye Aspect Ratio (EAR) shows whether the eye is open or closed.
4. The length of each blink decides dot or dash.
5. Pauses between blinks decide where a letter or word ends.
6. A lookup table turns the pattern into text.

A *start signal* keeps normal blinking from creating random letters. Hold your eyes shut for about 2 seconds to switch between SLEEPING and LISTENING.

## Requirements

- Python 3.11 (newer versions may not have matching library builds yet)
- A webcam
- Windows tested

## Setup


python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt


Download the face model into the project folder (this file is not stored in the repo):


Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -OutFile "face_landmarker.task"


## Run


python blink_morse.py


## Controls

- *Hold eyes shut for 2 seconds:* wake up or go to sleep
- *Quick blink:* dot
- *Long blink (about 1 second):* dash
- *Keep eyes open about 1.5 seconds:* finish a letter
- *Keep eyes open about 3 seconds:* add a space
- *c:* clear the text
- *q:* quit

## Known limitations

- Accuracy changes with lighting, camera angle and speed of blinking.
- Looking down at a phone can look like half-closed eyes.
- Blink timing settings may need adjusting for each person.

## Roadmap

- Auto-calibration for each person
- Light and sound Morse input
- A confirmation screen for decoded messages
- Testing with more people and lighting conditions

## Note

This project uses standard, public International Morse code only. It is a learning project and not a security or military system.
