import mediapipe
import os

print(f"Mediapipe file location: {mediapipe.__file__}")

try:
    print(f"Solutions available: {dir(mediapipe.solutions)}")
    print("SUCCESS: Mediapipe is working correctly.")
except AttributeError:
    print("ERROR: 'solutions' not found.")
    print("This confirms you likely have a file named 'mediapipe.py' in your folder")
    print("OR the installation is corrupt.")