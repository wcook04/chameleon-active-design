"""Exercise the archive register without a model, network, or private inputs."""

from hashlib import sha256
import json
from pathlib import Path
import re
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile, ZipInfo

from scripts.last_word.review_sources import (
    DEFAULT, MEMBERS, RETURN_TOPICS, SOURCE_MEMBER, public_url, read_return, read_sources,
)


def source(packet="CH01", suffix="01", **updates):
    return {
        "packet": packet,
        "id": f"{packet}-S{suffix}",
        "title": "Example paper",
        "url": "https://arxiv.org/abs/2601.01234v1",
        "version": "v1",
        "access": "full",
        **updates,
    }


def make_return(path, rows, *, extra=None, symlink=False):
    with ZipFile(path, "w") as archive:
        for name in sorted(MEMBERS - {SOURCE_MEMBER}):
            archive.writestr(name, "PRIVATE NOTES AND FINDINGS")
        member = ZipInfo(SOURCE_MEMBER)
        if symlink:
            member.create_system = 3
            member.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(member, "\n".join(json.dumps(row) for row in rows))
        if extra is not None:
            archive.writestr(extra, "UNEXPECTED")


FAKE_HOME = Path("/", "Users", "someone")


class ReviewSources(unittest.TestCase):
    def test_read_sources_preserves_ids_and_safe_labels(self):
        packet_rows = [
            source(suffix="03", url="project/runs/private/archive.json",
                   version=f"Supplied {FAKE_HOME / 'private.csv'}", access="partial"),
            source(suffix="01", url="literature/papers/attached.pdf",
                   primary_landing="https://arxiv.org/abs/2601.01234v1",
                   title="A | B [link] <img>", access="unavailable"),
            source(suffix="02", url=(FAKE_HOME / "secret.txt").as_uri()),
        ]
        rows = read_sources("\n".join(map(json.dumps, packet_rows)).encode(), "CH01")
        self.assertEqual([r.identifier for r in rows], ["CH01-S01", "CH01-S02", "CH01-S03"])
        self.assertEqual(rows[0].title, r"A \| B \[link\] &lt;img&gt;")
        self.assertEqual(rows[0].public_url, "https://arxiv.org/abs/2601.01234v1")
        self.assertEqual(rows[0].access, "unavailable")
        self.assertEqual(rows[1].local_label, "Packet-local source")
        self.assertEqual(rows[2].local_label, "Project · `archive.json`")
        self.assertNotIn("/Users", rows[2].version)

    def test_url_rejects_private_addresses_and_chat_links(self):
        for url in (
            "javascript:alert(1)", "https://127.0.0.1/a", "https://archive.internal/a",
            "https://account:password@example.org/a", "https://chatgpt.com/share/token",
            "https://claude.ai/share/token", "https://arxiv.org/abs/%2e%2e/record",
            "https://arxiv.org/abs/control%0Acharacter",
        ):
            with self.subTest(url=url):
                self.assertIsNone(public_url(url))
        self.assertEqual(public_url("https://openreview.net/forum?id=X-y1"),
                         "https://openreview.net/forum?id=X-y1")
        self.assertEqual(public_url("https://arxiv.org/abs/2601.01234?token=private#top"),
                         "https://arxiv.org/abs/2601.01234")

    def test_invalid_archives_and_records(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.zip"
            for rows, options, error in (
                ([source()], {"extra": "../unsafe"}, "four review files"),
                ([source()], {"symlink": True}, "regular files"),
                ([source("CH02")], {}, "invalid source ID"),
                ([source(), source()], {}, "duplicate source ID"),
                ([source(access="unknown")], {}, "invalid access"),
            ):
                with self.subTest(error=error):
                    make_return(path, rows, **options)
                    with self.assertRaisesRegex(ValueError, error):
                        read_return(path, "CH01")

    def test_command_writes_then_checks_snapshot(self):
        script = DEFAULT.parents[2] / "scripts/last_word/review_sources.py"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archives = []
            for i, topic in enumerate(RETURN_TOPICS, 1):
                packet = f"CH{i:02d}"
                filename = root / f"{packet}-{topic}-research-return.zip"
                make_return(filename, [source(packet)])
                archives.append(filename)
            register = root / "register.md"
            command = [sys.executable, str(script), directory, "--output", str(register)]
            subprocess.run(command, check=True)
            subprocess.run(command + ["--check"], check=True)

            data = register.read_text(encoding="utf-8")
            self.assertIn(sha256(archives[0].read_bytes()).hexdigest(), data)
            self.assertEqual(data.count("Example paper"), len(RETURN_TOPICS))
            self.assertNotIn("PRIVATE NOTES", data)

            make_return(archives[0], [source(version="v2")])
            check = subprocess.run(command + ["--check"], capture_output=True, text=True)
            self.assertEqual(check.returncode, 1)
            self.assertIn("stale", check.stderr)
            self.assertEqual(register.read_text(encoding="utf-8"), data)

    def test_shipped_register_has_all_review_references(self):
        data = DEFAULT.read_text(encoding="utf-8")
        ids = re.findall(r"^\| (CH\d\d-S\d\d) \| ", data, re.MULTILINE)
        self.assertEqual(len(ids), 298)
        self.assertEqual(ids, sorted(set(ids)))
        self.assertEqual(len(re.findall(r"\x60[0-9a-f]{64}\x60", data)), 7)
        self.assertNotIn(str(FAKE_HOME.parent) + "/", data)
