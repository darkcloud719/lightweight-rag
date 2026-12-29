from pathlib import Path

IGNORE_DIRS = {".venv", ".git", "__pycache__"}

def generate_tree(path: Path, prefix: str = ""):
    """
    Generate a tree structure of the given directory path.

    Args:
        path (Path): The directory path to generate the tree from.
        prefix (str): The prefix to use for the tree structure (used for recursion).

    Returns:
        str: A string representation of the directory tree.
    """

    lines = []
    entries = sorted(path.iterdir(), key=lambda e: (e.is_file(), e.name.lower()))

    for i, entry in enumerate(entries):
        if entry.name in IGNORE_DIRS:
            continue

        connector = "├── " if i < len(entries) - 1 else "└── "
        lines.append(f"{prefix}{connector}{entry.name}")

        if entry.is_dir():
            extension = "│   " if i < len(entries) - 1 else "    "
            lines.extend(generate_tree(entry, prefix + extension))

    return lines

root = Path.cwd()
tree_lines = generate_tree(root)

print(tree_lines)

with open("tree.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(tree_lines))