"""Keep README source links valid when Doxygen renders the C++ API site."""

import os
import sys
from pathlib import Path

from generate import website_readme

sys.stdout.write(website_readme(
    Path(sys.argv[1]).read_text(encoding="utf-8"),
    os.environ.get("GITHUB_SHA", "main"),
))
