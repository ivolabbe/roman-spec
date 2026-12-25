#!/usr/bin/env python3
"""Download named Roman WFI products from MAST into a folder. Standard library only; public data, no account.

    python fetch_mast.py files.txt            # into the folder of files.txt
    python fetch_mast.py files.txt DEST --threads 4
    python fetch_mast.py files.txt --list     # what is missing and how large, without a download

``files.txt`` has one product per line: its path below the folder, and its size in bytes if you know it::

    l2/r0106101001001001001_0001_wfi10_grism_cal.asdf   212530198
    catalogs/r01061_p_v01001001006001_054m53x61y61_f158_cat.parquet

The name of the file is the name of the product in the archive. A file that is complete is skipped; a download that stopped goes on
where it stopped (``<name>.part``); the size is checked against the list, or against what the archive announces.
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SERVICE = "https://mast.stsci.edu/search/roman_wfi/api/v0.1/retrieve_product"
AGENT = {"User-Agent": "romanspec-examples/1"}
CHUNK = 4 << 20


class _Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:   # show the redirect instead of following it
        return None


def location(name: str) -> str:
    """Address of a product: the archive redirects to a signed address at its storage, valid for a short time."""
    request = urllib.request.Request(f"{SERVICE}?{urllib.parse.urlencode({'product_name': name})}", headers=AGENT)
    try:
        urllib.request.build_opener(_Stay).open(request, timeout=120)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
            # the port in the address would go into the Host header and break the signature (403)
            return e.headers["Location"].replace(".amazonaws.com:443/", ".amazonaws.com/", 1)
        raise OSError(f"{name}: the archive answered {e.code} {e.reason}") from e
    raise OSError(f"{name}: the archive did not redirect to a file")


def listed(path: Path) -> list[tuple[str, int]]:
    """Path below the folder and size (-1: not given) of every product of a list."""
    rows = []
    for line in path.read_text().splitlines():
        words = line.split("#")[0].split()
        if words:
            rows.append((words[0], int(words[1]) if len(words) > 1 else -1))
    return rows


def complete(file: Path, size: int) -> bool:
    return file.is_file() and file.stat().st_size > 0 and size in (-1, file.stat().st_size)


def fetch(name: str, file: Path, size: int = -1, tries: int = 3) -> int:
    """Download one product to ``file`` and return its size; goes on from ``<file>.part`` if a download stopped before."""
    part, error = file.with_name(file.name + ".part"), None
    file.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        if attempt:
            time.sleep(20 * attempt)
        try:
            have = part.stat().st_size if part.exists() else 0
            if size >= 0 and have >= size:   # all of it came before the download stopped, or the part is of another file
                if have == size:
                    part.replace(file)
                    return have
                part.unlink()
                have = 0
            request = urllib.request.Request(location(name), headers=AGENT | ({"Range": f"bytes={have}-"} if have else {}))
            with urllib.request.urlopen(request, timeout=300) as r:
                if have and r.status != 206:   # the archive sends the whole file again
                    have = 0
                total = have + int(r.headers.get("Content-Length") or 0)
                with part.open("ab" if have else "wb") as out:
                    while chunk := r.read(CHUNK):
                        out.write(chunk)
            got = part.stat().st_size
            if got != (size if size >= 0 else total):
                if got > (size if size >= 0 else total):
                    part.unlink()   # not a part of this file
                raise OSError(f"{got} bytes, expected {size if size >= 0 else total}")
            part.replace(file)
            return got
        except urllib.error.HTTPError as e:
            if e.code == 416:   # the part is already as long as the file, or longer
                part.unlink(missing_ok=True)
            error = OSError(f"HTTP {e.code} {e.reason}")
        except (OSError, ValueError) as e:
            error = e
    raise OSError(f"{name}: {error}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("files", type=Path, help="list of products: path below the folder, optional size in bytes")
    p.add_argument("dest", type=Path, nargs="?", help="folder (default: that of the list)")
    p.add_argument("--threads", type=int, default=2, help="downloads at the same time (default 2)")
    p.add_argument("--list", action="store_true", help="say what is missing, download nothing")
    a = p.parse_args(argv)
    dest = a.dest or a.files.parent
    todo = [(f, s) for f, s in listed(a.files) if not complete(dest / f, s)]
    known = sum(s for _, s in todo if s > 0)
    print(f"{len(listed(a.files)) - len(todo)} of {len(listed(a.files))} products are in {dest}; {len(todo)} to download, {known / 1e6:.0f} MB"
          + (" or more" if any(s < 0 for _, s in todo) else ""))
    if a.list or not todo:
        for f, s in todo:
            print(f"  {f}  {s / 1e6:.1f} MB" if s >= 0 else f"  {f}")
        return 0
    t0 = time.time()

    def one(row: tuple[str, int]) -> tuple[int, str]:
        try:
            got = fetch(Path(row[0]).name, dest / row[0], row[1])
        except OSError as e:
            return 0, f"{row[0]}: {e}"
        print(f"  {row[0]}", flush=True)
        return got, ""
    with ThreadPoolExecutor(max(1, a.threads)) as pool:
        results = list(pool.map(one, todo))
    seconds, done, failed = max(time.time() - t0, 1e-3), sum(n for n, _ in results), [e for _, e in results if e]
    print(f"{len(todo) - len(failed)} products, {done / 1e6:.0f} MB in {seconds:.0f} s ({done / 1e6 / seconds:.1f} MB/s); {len(failed)} failed")
    for f in failed:
        print(f"  failed: {f}", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
