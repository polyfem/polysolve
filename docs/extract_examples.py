"""Extract the actual README C++ programs for compilation by CMake."""

import argparse
import re
from pathlib import Path


def extract(readme, output):
    text = readme.read_text(encoding="utf-8")
    blocks = re.findall(r"^```(?:cpp|c\+\+)\n(.*?)^```\s*$", text, re.M | re.S)
    examples = re.findall(
        r"<!-- example: ([a-z_]+) -->\s*\n```cpp\n(.*?)^```\s*$",
        text, re.M | re.S,
    )
    names = [name for name, _ in examples]
    if len(examples) != len(blocks) or len(names) != len(set(names)):
        raise ValueError("Every C++ block needs a unique '<!-- example: name -->' marker")
    if set(names) != {"linear", "nonlinear", "mixed_integer"}:
        raise ValueError("Expected the linear, nonlinear, and mixed_integer examples")
    output.mkdir(parents=True, exist_ok=True)
    for name, code in examples:
        path = output / f"{name}.cpp"
        # Avoid recompiling unchanged examples after unrelated README edits.
        if not path.exists() or path.read_text(encoding="utf-8") != code:
            path.write_text(code, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readme", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.readme, args.output)
