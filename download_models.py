"""Download the MediaPipe face-landmark model (one time, ~4 MB).

Author: Victoria Yefymenko
"""
import sys
import urllib.request

from simulator.landmarks import MODEL_PATH, MODEL_URL


def main():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        print("Model already present:", MODEL_PATH)
        return 0
    print("Downloading", MODEL_URL)
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as e:
        print("Download failed:", e)
        print("Open the URL above in a browser and save it as", MODEL_PATH)
        return 1
    print("Saved", MODEL_PATH, MODEL_PATH.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
