"""/events bookkeeping of the live web front end (tools/live_web.py) against the physics log's own line format."""
from __future__ import annotations

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("live_web", Path(__file__).resolve().parents[1] / "tools" / "live_web.py")
lw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lw)


def _live(tmp_path, monkeypatch, log: str) -> Path:
    monkeypatch.setattr(lw, "LIVE", tmp_path)
    (tmp_path / "inbox").mkdir()
    (tmp_path / "physics.log").write_text(log, encoding="utf-8")
    return tmp_path


def test_prompt_is_marked_spliced_with_its_length(tmp_path, monkeypatch):
    live = _live(tmp_path, monkeypatch, "[live] armed\n")
    prompts = lw.Prompts()
    it = prompts.send("wave with the right hand")
    clip = f"0007_{it['name']}"
    (live / "inbox" / f"{clip}.npz").write_bytes(b"")
    ev = prompts.refresh()[-1]
    assert ev["clip"] == f"{clip}.npz" and ev["spliced"] is None
    # the exact line live_reference.py prints: the clip's stem, then (length s, latency ms)
    with (live / "physics.log").open("a", encoding="utf-8") as f:
        f.write(f"[live] t=  12.40s splice {clip} (5.6 s, 3.1 ms)\n")
    ev = prompts.refresh()[-1]
    assert ev["spliced"] == 12.4 and ev["splice_len_s"] == 5.6 and ev["splice_s"] is not None


def test_other_clips_do_not_mark_a_prompt(tmp_path, monkeypatch):
    live = _live(tmp_path, monkeypatch, "")
    prompts = lw.Prompts()
    it = prompts.send("squat")
    (live / "inbox" / f"0001_{it['name']}.npz").write_bytes(b"")
    (live / "physics.log").write_text("[live] t=   2.00s splice 0002_other (4.0 s, 1.0 ms)\n", encoding="utf-8")
    assert prompts.refresh()[-1]["spliced"] is None


def test_restarts_are_counted_by_reason(tmp_path, monkeypatch):
    _live(tmp_path, monkeypatch, "[live] armed\n[live] fall: reference restarted at the idle clip\n"
                                 "[live] time-out: reference restarted at the idle clip\n"
                                 "[live] fall: reference restarted at the idle clip\n")
    st = lw._physics_status()
    assert st["restarts"] == {"fall": 2, "time-out": 1} and st["running"]
