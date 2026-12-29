import sys
from core import FaceDetector, StudentRegistry


def main():
    name = " ".join(sys.argv[1:]) or input("Student name: ")
    registry = StudentRegistry(FaceDetector())
    try:
        name = registry.clean(name)
    except ValueError as e:
        sys.exit(str(e))
    print(f"Registering {name}. Look at the camera and move your head slowly.")
    saved = registry.capture(name)
    print(f"Saved {saved} photos for {name}. Next: python train.py")


if __name__ == "__main__":
    main()