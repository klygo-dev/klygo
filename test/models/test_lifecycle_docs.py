"""Verify syntax, dogfooding rules, and doc-to-code synchronization for lifecycle guides."""

from __future__ import annotations

import py_compile
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LIFECYCLE_EXAMPLES = REPO / "examples" / "lifecycle"
LIFECYCLE_DOCS = REPO / "docs" / "models" / "lifecycle"


class TestLifecycleDocsAndExamples(unittest.TestCase):
    """Ensure every lifecycle script compiles, avoids pathlib.Path, and matches its Markdown doc."""

    def test_examples_compile_and_sync_with_docs(self) -> None:
        slug_dirs = sorted(p for p in LIFECYCLE_EXAMPLES.iterdir() if p.is_dir() and not p.name.startswith("_"))
        self.assertGreaterEqual(len(slug_dirs), 1)
        for slug_dir in slug_dirs:
            doc_path = LIFECYCLE_DOCS / f"{slug_dir.name}.md"
            self.assertTrue(doc_path.is_file(), f"Missing lifecycle doc: {doc_path}")
            doc_text = doc_path.read_text(encoding="utf-8")
            code_blocks = [
                block.strip()
                for block in re.findall(r"```python\n(.*?)\n```", doc_text, flags=re.DOTALL)
            ]
            for script in sorted(slug_dir.glob("*.py")):
                with self.subTest(slug=slug_dir.name, script=script.name):
                    py_compile.compile(str(script), doraise=True)
                    source = script.read_text(encoding="utf-8").strip()
                    self.assertNotIn("from pathlib import Path", source)
                    self.assertIn(
                        source,
                        code_blocks,
                        f"{script.relative_to(REPO)} is out of sync with {doc_path.relative_to(REPO)}",
                    )


if __name__ == "__main__":
    unittest.main()
