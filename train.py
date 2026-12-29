from core import FaceRecognizer


def main():
    report = FaceRecognizer().train()
    print("Training complete")
    for key, value in report.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()