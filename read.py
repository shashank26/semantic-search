from pathlib import Path

__all__ = ["content"]

folder = Path("./python-docs")
content = ""  # open("./python-docs/glossary.txt").read()


def read_files(folder: Path) -> str:
    global content
    for file in folder.glob("*.txt"):
        if file.is_file() and file.suffix == ".txt":
            print(f"Reading file: {file}")
            with open(file, "r") as f:
                content += f.read()
            content += "\n\n"
        elif file.is_dir():
            print(f"Entering directory: {file}")
            read_files(file)


read_files(folder)
