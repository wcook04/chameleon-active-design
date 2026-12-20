"""Build the source register from the seven archived literature-review returns."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from html import escape
from io import BytesIO
import json
from pathlib import Path
import re
import stat
import sys
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from zipfile import BadZipFile, ZipFile
from zlib import error as DeflateError


DEFAULT = Path(__file__).resolve().parents[2] / "docs/last-word/review-sources.md"
RETURN_TOPICS = ("table", "strategy", "provenance", "measurement", "circuits",
                 "transfer", "identification")
SOURCE_MEMBER = "02_SOURCES.jsonl"
MEMBERS = {"01_FINDINGS.md", SOURCE_MEMBER, "03_SEARCH_LOG.md", "04_HANDOFF.md"}
MAX_MEMBER_BYTES = 1024 * 1024
MAX_ZIP_BYTES = 2 * MAX_MEMBER_BYTES
ACCESS_LABELS = {
    "full": "Full",
    "partial": "Partial",
    "abstract": "Abstract",
    "metadata": "Metadata only",
    "unavailable": "Unavailable",
}
CHAT_HOSTS = (
    "chatgpt.com", "chat.openai.com", "claude.ai", "gemini.google.com", "g.co",
    "grok.com", "chat.deepseek.com", "copilot.microsoft.com", "perplexity.ai", "poe.com",
)
DOMAIN = re.compile(
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}"
)
PRIVATE_TEXT = re.compile(
    r"(?:\b(?:https?://|file:)|(?<!\w)(?:~/|/(?:Users|home|private|Volumes|mnt)/)|"
    r"\b[A-Za-z]:[\\/])\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",
    re.IGNORECASE,
)
PACKET_PATH = re.compile(r"\b(?:project|runs|results|literature)/(?:[\w.-]+/)*([\w.-]+)")
UNCERTAIN_VERSION = re.compile(
    r"(?:version|edition|revision|v[0-9]+ identity)[^.]{0,55}"
    r"(?:unverified|unresolved|not (?:independently |positively )?verified)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Source:
    identifier: str
    title: str
    public_url: str | None
    local_label: str
    version: str
    access: str


@dataclass(frozen=True)
class Return:
    filename: str
    digest: str
    sources: tuple[Source, ...]


def public_url(value: str) -> str | None:
    """Keep ordinary cited HTTPS links and discard private destinations and URL parameters."""
    if not value.isascii() or any(ch.isspace() or not ch.isprintable() for ch in value):
        return None
    try:
        parts = urlsplit(value)
        host = parts.hostname or ""
    except ValueError:
        return None
    if (parts.scheme != "https" or parts.netloc.lower() != host or len(host) > 253
            or not DOMAIN.fullmatch(host) or host.endswith((".local", ".internal", ".test"))
            or any(host == chat or host.endswith("." + chat) for chat in CHAT_HOSTS)
            or parts.path in {"", "/"}):
        return None
    path = unquote(parts.path)
    if not re.fullmatch(r"/[A-Za-z0-9._~!$&'+,;=:@%/() -]+", path):
        return None
    if any(piece in {".", ".."} for piece in path.split("/")):
        return None
    path = quote(path, safe="/._~-")
    query = ""
    if host == "openreview.net" and path in {"/forum", "/pdf"}:
        if not re.fullmatch(r"id=[A-Za-z0-9_-]+", parts.query):
            return None
        query = parts.query
    return urlunsplit(("https", host, path, query, ""))


def local_label(value: str) -> str:
    """Expose the name of a recognized packet member without its directory path."""
    roots = {"project": "Project", "game": "Game materials", "literature": "Literature"}
    path = value.rstrip("/").split("/")
    if (len(path) >= 2 and path[0] in roots
            and all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part) for part in path)):
        return f"{roots[path[0]]} · `{path[-1]}`"
    if value == "01_EVIDENCE.md":
        return "Packet guide · `01_EVIDENCE.md`"
    return "Packet-local source"


def table_text(value: str, limit: int) -> str:
    value = "".join(ch if ch.isprintable() or ch.isspace() else " " for ch in value)
    value = PRIVATE_TEXT.sub(" [redacted]", value)
    value = PACKET_PATH.sub(r"\1", value)
    value = " ".join(value.split())
    if len(value) > limit:
        value = value[:limit - 1].rsplit(" ", 1)[0].rstrip(",; ") + "…"
    return re.sub(r"([\\`*_~\[\]|])", r"\\\1", escape(value, quote=False))


def reported_version(version: str, notes: str) -> str:
    text, separator, detail = version.partition("; ")
    if len(version) <= 110 or not separator:
        text = version
    elif len(text) + len(detail.partition("; ")[0]) + 2 <= 110:
        text = text + separator + detail.partition("; ")[0]
    result = table_text(text, 110)
    if (UNCERTAIN_VERSION.search(version) or UNCERTAIN_VERSION.search(notes)) and not (
        UNCERTAIN_VERSION.search(text)
    ):
        result += " *(version uncertain)*"
    return result


def read_sources(data: bytes, packet: str) -> tuple[Source, ...]:
    rows = {}
    for number, line in enumerate(data.decode("utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        fields = ("id", "packet", "title", "url", "version", "access")
        if not isinstance(row, dict) or any(not isinstance(row.get(field), str)
                                            or not row[field].strip() for field in fields):
            raise ValueError(f"invalid source record at line {number}")
        identifier = row["id"]
        if row["packet"] != packet or not re.fullmatch(rf"{packet}-S[0-9]{{2}}", identifier):
            raise ValueError(f"invalid source ID at line {number}")
        if identifier in rows:
            raise ValueError(f"duplicate source ID {identifier}")
        if row["access"] not in ACCESS_LABELS:
            raise ValueError(f"invalid access at {identifier}")
        landing = row.get("primary_landing", "")
        notes = row.get("version_check", "")
        if not isinstance(landing, str) or not isinstance(notes, str):
            raise ValueError(f"invalid source metadata at {identifier}")
        link = public_url(row["url"]) or public_url(landing)
        rows[identifier] = Source(
            identifier, table_text(row["title"], 180), link, local_label(row["url"]),
            reported_version(row["version"], notes), row["access"],
        )
    if not rows:
        raise ValueError("empty source register")
    return tuple(rows[identifier] for identifier in sorted(rows))


def read_return(path: Path, packet: str) -> Return:
    try:
        with path.open("rb") as handle:
            data = handle.read(MAX_ZIP_BYTES + 1)
        if len(data) > MAX_ZIP_BYTES:
            raise ValueError("return ZIP exceeds size limit")
        with ZipFile(BytesIO(data)) as archive:
            members = archive.infolist()
            if len(members) != len(MEMBERS) or {m.orig_filename for m in members} != MEMBERS:
                raise ValueError("expected the four review files at the root of the ZIP")
            for member in members:
                mode = member.external_attr >> 16
                if (stat.S_IFMT(mode) not in {0, stat.S_IFREG}
                        or member.file_size > MAX_MEMBER_BYTES or member.flag_bits & 1):
                    raise ValueError("expected small, unencrypted regular files")
            sources = read_sources(archive.read(SOURCE_MEMBER), packet)
    except (OSError, ValueError, BadZipFile, DeflateError, NotImplementedError, RuntimeError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    return Return(path.name, sha256(data).hexdigest(), sources)


def render(returns: tuple[Return, ...]) -> str:
    sources = tuple(source for item in returns for source in item.sources)
    access = Counter(source.access for source in sources)
    public = sum(source.public_url is not None for source in sources)
    lines = [
        "# Literature-review source register",
        "",
        f"The seven returns list **{len(sources)} source references**, including {public} with a "
        f"public source URL and {len(sources) - public} with a packet-local label. "
        "IDs belong to their original review. A source cited in two reviews keeps both IDs.",
        "",
        f"Reported access was {access['full']} full, {access['partial']} partial, "
        f"{access['abstract']} abstract, {access['metadata']} metadata only, and "
        f"{access['unavailable']} unavailable. Metadata-only and unavailable rows "
        "record leads. Version and access summarize the returns' descriptions of the copies "
        "consulted, which can include supplied PDFs and mirrors. The register makes no network calls.",
        "",
        "## Return archive checksums",
        "",
        "| Archive | References | Public URL | Packet-local | SHA-256 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for item in returns:
        item_public = sum(source.public_url is not None for source in item.sources)
        lines.append(f"| `{item.filename}` | {len(item.sources)} | {item_public} | "
                     f"{len(item.sources) - item_public} | `{item.digest}` |")

    lines.extend((
        "",
        "To compare this register with the seven return ZIPs in a local directory, run "
        "`python scripts/last_word/review_sources.py --check <returns-directory>` from the "
        "repository root. The command reads the source lists inside the ZIPs.",
        "",
        "## Sources",
        "",
        "| ID | Title | Source | Reported version | Reported access |",
        "| --- | --- | --- | --- | --- |",
    ))
    for source in sources:
        locator = f"[Public source](<{source.public_url}>)" if source.public_url else source.local_label
        lines.append(f"| {source.identifier} | {source.title} | {locator} | {source.version} | "
                     f"{ACCESS_LABELS[source.access]} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("returns_dir", type=Path, help="Directory containing the seven return ZIPs.")
    parser.add_argument("--output", type=Path, default=DEFAULT, help="Path to the Markdown register.")
    parser.add_argument("--check", action="store_true", help="Check the existing register.")
    args = parser.parse_args()
    try:
        returns = tuple(
            read_return(args.returns_dir / f"CH{number:02d}-{topic}-research-return.zip",
                        f"CH{number:02d}")
            for number, topic in enumerate(RETURN_TOPICS, start=1)
        )
        expected = render(returns).encode("utf-8")
        if args.check:
            if args.output.read_bytes() != expected:
                raise ValueError(f"{args.output.name} is stale. Regenerate without --check.")
        else:
            args.output.write_bytes(expected)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
