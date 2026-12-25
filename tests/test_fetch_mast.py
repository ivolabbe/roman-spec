"""``examples/fetch_mast.py`` against a local stand-in for the archive: the redirect, a download that goes on, sizes, and files that are there."""
import importlib.util
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("fetch_mast", Path(__file__).parents[1] / "examples/fetch_mast.py")
fetch_mast = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_mast)
DATA = {"a_cal.asdf": bytes(range(256)) * 400, "b_cat.parquet": b"PAR1" + b"x" * 5000}


class Archive(BaseHTTPRequestHandler):
    """``/retrieve?product_name=X`` redirects to ``/store/X``, which serves the file and honors ``Range``."""

    seen: list[str] = []

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/retrieve"):
            name = self.path.split("product_name=")[1]
            self.send_response(307 if name in DATA else 404)
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/store/{name}")
            self.end_headers()
            return
        body, start = DATA[self.path.rsplit("/", 1)[1]], 0
        Archive.seen.append(self.headers.get("Range") or "all")
        if self.headers.get("Range"):
            start = int(self.headers["Range"].split("=")[1].rstrip("-"))
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        self.wfile.write(body[start:])

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def archive(monkeypatch) -> None:  # noqa: ANN001
    server = ThreadingHTTPServer(("127.0.0.1", 0), Archive)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(fetch_mast, "SERVICE", f"http://127.0.0.1:{server.server_port}/retrieve")
    Archive.seen.clear()
    yield
    server.shutdown()


def test_products_of_a_list_arrive_whole_and_only_once(archive: None, tmp_path: Path, capsys) -> None:
    n = len(DATA["a_cal.asdf"])
    (tmp_path / "files.txt").write_text(f"# images, then catalogs\nl2/a_cal.asdf {n}\ncatalogs/b_cat.parquet   # size not known\n")
    assert fetch_mast.listed(tmp_path / "files.txt") == [("l2/a_cal.asdf", n), ("catalogs/b_cat.parquet", -1)]
    (tmp_path / "l2").mkdir()
    (tmp_path / "l2/a_cal.asdf.part").write_bytes(DATA["a_cal.asdf"][:30000])        # a download that stopped
    assert fetch_mast.main([str(tmp_path / "files.txt"), "--list"]) == 0 and "2 to download" in capsys.readouterr().out and not Archive.seen
    assert fetch_mast.main([str(tmp_path / "files.txt")]) == 0
    assert (tmp_path / "l2/a_cal.asdf").read_bytes() == DATA["a_cal.asdf"] and (tmp_path / "catalogs/b_cat.parquet").read_bytes() == DATA["b_cat.parquet"]
    assert sorted(Archive.seen) == ["all", "bytes=30000-"] and not list(tmp_path.rglob("*.part"))
    assert fetch_mast.main([str(tmp_path / "files.txt")]) == 0 and len(Archive.seen) == 2   # both are there: nothing is asked for again


def test_a_wrong_size_and_a_missing_product_fail_and_say_so(archive: None, tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(fetch_mast.time, "sleep", lambda _: None)
    (tmp_path / "files.txt").write_text("a_cal.asdf 5\nnone_cal.asdf\n")
    assert fetch_mast.main([str(tmp_path / "files.txt"), str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert "a_cal.asdf" in err and "expected 5" in err and "none_cal.asdf" in err and "404" in err
    assert not (tmp_path / "out/a_cal.asdf").exists() and not (tmp_path / "out/none_cal.asdf").exists()
