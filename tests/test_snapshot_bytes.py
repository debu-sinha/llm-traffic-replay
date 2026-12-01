"""Byte-preserving input snapshots through the real filesystem."""
import hashlib
from pathlib import Path

from traffic_replay.runner import RunConfig, _read_stable_bytes, _snapshot_run_inputs


def test_snapshot_preserves_crlf_and_control_z(tmp_path):
    original = tmp_path / "prompts.txt"
    raw = b"first\r\nsecond\r\ncontrol:\x1a\r\nlast\n"
    original.write_bytes(raw)
    captured, info = _read_stable_bytes(str(original), input_kind="prompts")
    assert captured == raw
    assert info.st_size == len(raw)

    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    config = RunConfig(
        endpoint={"base_url": "https://example.invalid", "path": "/invocations"},
        prompts_file=str(original),
    )
    frozen, metadata = _snapshot_run_inputs(config, snapshots)
    assert Path(frozen.prompts_file).read_bytes() == raw
    assert metadata["prompts"]["bytes"] == len(raw)
    assert metadata["prompts"]["sha256"] == hashlib.sha256(raw).hexdigest()
