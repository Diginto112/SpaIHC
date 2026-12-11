import argparse
from pathlib import Path
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description="Check paired image files for decoding errors.")
    parser.add_argument("--root", required=True, help="Directory containing trainA and trainB")
    args = parser.parse_args()

    root = Path(args.root)
    dirs = [root / "trainA", root / "trainB"]
    bad = []
    total = 0

    for directory in dirs:
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing image directory: {directory}")
        for path in sorted(directory.glob("*.jpg")):
            total += 1
            try:
                with Image.open(path) as image:
                    image.load()
            except Exception as error:
                bad.append((str(path), repr(error)))

    print(f"checked images: {total}")
    print(f"bad images: {len(bad)}")

    with Path("bad_images.txt").open("w", encoding="utf-8") as output:
        for path, error in bad:
            print(path, "=>", error)
            output.write(path + "\t" + error + "\n")


if __name__ == "__main__":
    main()
