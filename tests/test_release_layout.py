"""Check links, evidence inventory coverage, and public-tree hygiene."""

from pathlib import Path
import re
from subprocess import CalledProcessError, run
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from scripts import build_report
from scripts.check_layout import PAPER_PDFS, REQUIRED, ROOT, candidate_paths, nonregular_paths


MARKDOWN_TARGET = r'(<[^>\n]+>|[^\s)>]+)'
INLINE_LINK = re.compile(r'\]\(' + MARKDOWN_TARGET)
REFERENCE = re.compile(r'^ {0,3}\[[^\]\n]+\]:\s+' + MARKDOWN_TARGET, re.MULTILINE)
HTML_TARGET = re.compile(r"""\b(?:href|src)=["']([^"']+)["']""")
PRIVATE_TEXT = {
    "machine-specific path": re.compile(r"(?:/(?:Users|home|Volumes)/|[A-Za-z]:\\Users\\|file:[/]{2})"),
    "private workspace": re.compile(r"\bai[_-]workflow\b|[.]gemini/antigravity", re.IGNORECASE),
    "private conversation reference": re.compile(
        r"\b(?:personal|private)\s+correspondence\b|"
        r"\bDec(?:ember)?\.?\s+4\s+protocol\b|\bsuggestion\s+to\s+disable\s+KV\b",
        re.IGNORECASE,
    ),
    "likely credential": re.compile(
        r"\b(?:gh[pousr]_|github_pat_|hf_)[A-Za-z0-9_]{30,}\b|"
        r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    ),
}


def markdown_prose(text: str) -> str:
    return re.sub(r"^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$", "", text, flags=re.M | re.S)


def markdown_targets(text: str) -> set[str]:
    prose = markdown_prose(text)
    return {
        match.group(1).strip("<>")
        for pattern in (INLINE_LINK, REFERENCE, HTML_TARGET)
        for match in pattern.finditer(prose)
    }


def markdown_anchors(text: str) -> set[str]:
    prose = markdown_prose(text)
    anchors = set(re.findall(r"""\bid=["']([^"']+)["']""", prose))
    counts: dict[str, int] = {}
    for title in re.findall(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$", prose, re.M):
        title = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", title).lower()
        slug = re.sub(r"[^\w -]", "", title).replace(" ", "-")
        count = counts.get(slug, 0)
        anchors.add(f"{slug}-{count}" if count else slug)
        counts[slug] = count + 1
    return anchors


class TestReleaseLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = candidate_paths()
        irregular = nonregular_paths(cls.paths, index=False)
        if irregular:
            raise ValueError(f"Release candidates must be regular files: {sorted(irregular)}")
        cls.text = {
            name: (ROOT / name).read_text(encoding="utf-8")
            for name in cls.paths if name not in PAPER_PDFS
        }
        cls.markdown = {name: text for name, text in cls.text.items() if name.endswith(".md")}
        cls.directories = {parent for name in cls.paths for parent in Path(name).parents}

    def test_local_markdown_routes(self):
        for name, prose in sorted(self.markdown.items()):
            for target in sorted(markdown_targets(prose)):
                with self.subTest(source=name, target=target):
                    url = urlsplit(target)
                    if url.scheme in {"https", "http", "mailto"}:
                        continue
                    self.assertFalse(url.scheme or url.netloc, "unsupported URI or absolute host")
                    path = (ROOT / name).parent / unquote(url.path) if url.path else ROOT / name
                    destination = path.resolve().relative_to(ROOT)
                    self.assertTrue(
                        destination.as_posix() in self.paths or destination in self.directories,
                        f"Missing tracked destination {destination}",
                    )
                    if url.fragment and destination.as_posix() in self.markdown:
                        self.assertIn(unquote(url.fragment), markdown_anchors(self.markdown[destination.as_posix()]))

    def test_results_inventory_links_each_payload(self):
        inventory = markdown_targets(self.markdown["results/README.md"])
        documented = {str(Path("results") / unquote(urlsplit(target).path)) for target in inventory}
        self.assertIn("results/day_run/README.md", documented)
        for target in markdown_targets(self.markdown["results/day_run/README.md"]):
            documented.add(str(Path("results/day_run") / unquote(urlsplit(target).path)))
        expected = {
            name for name in self.paths
            if name.startswith("results/") and Path(name).suffix in {".json", ".svg"}
        }
        self.assertTrue(expected)
        self.assertEqual(expected - documented, set(), "Each archived result needs an inventory link")

    def test_figures_are_valid_standalone_svg(self):
        namespace = "{http://www.w3.org/2000/svg}"
        for name, text in sorted(self.text.items()):
            if not name.endswith(".svg"):
                continue
            with self.subTest(figure=name):
                root = ElementTree.fromstring(text)
                self.assertEqual(root.tag, namespace + "svg")
                ids = {item.attrib["id"] for item in root.iter() if "id" in item.attrib}
                for item in root.iter():
                    self.assertNotEqual(item.tag, namespace + "script")
                    for attribute, target in item.attrib.items():
                        if attribute.rsplit("}", 1)[-1] == "href":
                            self.assertTrue(target.startswith("#") and target[1:] in ids, "External or dangling SVG asset")

    def test_release_tree_excludes_private_markers(self):
        for name, text in sorted(self.text.items()):
            for label, pattern in PRIVATE_TEXT.items():
                match = pattern.search(text)
                self.assertIsNone(match, f"{name} contains {label}")

    def test_publication_pdfs_are_present(self):
        for name in sorted(PAPER_PDFS):
            with self.subTest(document=name):
                self.assertIn(name, self.paths)
                with (ROOT / name).open("rb") as stream:
                    self.assertEqual(stream.read(5), b"%PDF-")


class TestPublicationBuild(unittest.TestCase):
    def test_failed_supplement_build_preserves_publication_outputs(self):
        with TemporaryDirectory() as root:
            paper = Path(root)
            for document in build_report.DOCUMENTS:
                (paper / f"{document}.tex").write_text("source", encoding="utf-8")
            previous = {"evidence.tex": b"old evidence", "report.pdf": b"old report", "annex.pdf": b"old annex"}
            for name, content in previous.items():
                (paper / name).write_bytes(content)

            def compile_document(command, *, cwd, check):
                if command[1] == "annex.tex":
                    raise CalledProcessError(1, command)
                (cwd / "report.pdf").write_bytes(b"new report")

            with (
                patch.object(build_report, "PAPER", paper),
                patch.object(build_report, "render_report_figures"),
                patch.object(build_report.subprocess, "run", side_effect=compile_document),
                self.assertRaises(CalledProcessError),
            ):
                build_report.build_pdf("new evidence")

            for name, content in previous.items():
                self.assertEqual((paper / name).read_bytes(), content)


class TestCandidateLayout(unittest.TestCase):
    def test_misplaced_results_and_staged_view(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run(["git", "init", "-q", str(root)], check=True)
            for name in REQUIRED:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture", encoding="utf-8")
            checker = root / "scripts/check_layout.py"
            checker.write_bytes((ROOT / "scripts/check_layout.py").read_bytes())
            for name in ("results/data/example.json", "results/figures/example.svg"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture", encoding="utf-8")
            run(["git", "add", "."], cwd=root, check=True)

            def check(*args):
                return run([sys.executable, str(checker), *args], cwd=root, capture_output=True, text=True)

            self.assertEqual(check().returncode, 0)
            for name in ("results/example.json", "results/data/example.svg", "results/figures/example.json",
                         "results/scratch/example.json", "results/last_word/raw_trial.json",
                         "scripts/last_word/bank.json", "scripts/run_overnight_last_word.py",
                         "scripts/pilots/readout.npz", "docs/last-word/pilot.svg"):
                with self.subTest(name=name):
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("fixture", encoding="utf-8")
                    result = check()
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(name, result.stdout)
                    self.assertEqual(check("--index").returncode, 0)
                    path.unlink()

            misplaced = root / "results/example.json"
            misplaced.write_text("fixture", encoding="utf-8")
            run(["git", "add", "results/example.json"], cwd=root, check=True)
            misplaced.unlink()
            self.assertEqual(check().returncode, 0)
            result = check("--index")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("results/example.json", result.stdout)


if __name__ == "__main__":
    unittest.main()
