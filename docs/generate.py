"""Publish the curated README and generate the three MkDocs parameter pages."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SPECS = {
    "linear": "Linear solver",
    "nonlinear": "Nonlinear solver",
    "mixed-integer": "Mixed-integer solver",
}


def validate_spec(path):
    rules = json.loads(path.read_text(encoding="utf-8"))
    for rule in rules:
        if not rule.get("doc", "").strip():
            raise ValueError(f"{path.name}: missing description for {rule['pointer']}")
    # spec2html walks from / through optional/required fields and list elements.
    # A disconnected rule would silently disappear from the published reference.
    reachable, pending = set(), ["/"]
    while pending:
        pointer = pending.pop()
        if pointer in reachable:
            continue
        reachable.add(pointer)
        for rule in (r for r in rules if r["pointer"] == pointer):
            children = rule.get("required", []) + rule.get("optional", [])
            if rule["type"] == "list":
                children = [*children, "*"]
            pending.extend(pointer.rstrip("/") + "/" + child for child in children)
    missing = {rule["pointer"] for rule in rules} - reachable
    if missing:
        raise ValueError(f"{path.name}: unreachable reference entries: {sorted(missing)}")


def website_readme(text, source_ref):
    base = f"https://github.com/polyfem/polysolve/blob/{quote(source_ref, safe='')}/"

    def replace_link(match):
        target = match.group(0)
        if not target or target.startswith(("#", "/")) or urlsplit(target).scheme:
            return match.group(0)
        return base + target

    return re.sub(r"(?<=\]\()[^)\s]+(?=\))", replace_link, text)


def generate(jse, output, source_ref):
    generator = jse / "docs" / "spec2html.py"
    if not generator.is_file():
        raise ValueError(f"Cannot find {generator}")
    for name in SPECS:
        validate_spec(ROOT / f"{name}-solver-spec.json")
    (output / "polysolve-reference").mkdir(parents=True, exist_ok=True)
    (output / "polysolve-overview.md").write_text(
        website_readme((ROOT / "README.md").read_text(encoding="utf-8"), source_ref),
        encoding="utf-8",
    )
    for name, title in SPECS.items():
        page = output / "polysolve-reference" / f"{name}.md"
        subprocess.run([
            sys.executable, str(generator),
            "-i", str(ROOT / f"{name}-solver-spec.json"),
            "--include-dirs", str(ROOT), "-o", str(page), "-t", f"{title} parameters",
        ], check=True)
        # spec2html's Markdown template has no page heading.
        body = page.read_text(encoding="utf-8")
        page.write_text(
            f"# {title} parameters\n\n"
            f"Generated from [{name}-solver-spec.json]"
            f"(https://github.com/polyfem/polysolve/blob/{quote(source_ref, safe='')}/"
            f"{name}-solver-spec.json).\n\n" + body,
            encoding="utf-8",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jse", required=True, type=Path, help="JSON Specification Engine checkout")
    parser.add_argument("--output", required=True, type=Path, help="Website docs directory")
    parser.add_argument("--source-ref", default="main", help="Git ref for links back to source")
    args = parser.parse_args()
    generate(args.jse.resolve(), args.output.resolve(), args.source_ref)
