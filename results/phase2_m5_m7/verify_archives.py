#!/usr/bin/env python3
"""CPU-only verification of the three ORIGINAL Colab run ZIP bundles.
Usage: python3 verify_archives.py m5_m6.zip m7_a100.zip m7_l4.zip
No model download, Colab credits or non-stdlib dependencies.
"""
import csv
import hashlib
import io
import json
import re
import statistics
import sys
import zipfile
from pathlib import Path

REQUIRED = {"m5_m6": 4, "m7_a100": 10, "m7_l4": 11}
EXPECTED = {
    "arm1": (474.974, 108.844, 20726.0, 0),
    "arm2": (128.878, 74.463, 17372.0, 8),
    "arm3": (349.436, 56.950, 20458.0, 0),
    "arm4": (119.522, 45.329, 17106.0, 8),
}
PROTOCOL = "00b1d0f77bdac4e22f3cefc634d734ea98e7cfe910ca9d177127c3fe049856e0"


def verify_zip(path):
    with zipfile.ZipFile(path) as z:
        entries = [n for n in z.namelist() if n.endswith("/SHA256SUMS")]
        assert len(entries) == 1, f"{path}: expected one SHA256SUMS"
        root = entries[0][:-len("SHA256SUMS")]
        kind = next((key for key in REQUIRED if root.startswith(key)), None)
        assert kind, f"{path}: unrecognized root {root}"
        lines = z.read(root + "SHA256SUMS").decode().strip().splitlines()
        assert len(lines) == REQUIRED[kind], (kind, len(lines))
        for line in lines:
            digest, rel = line.split("  ", 1)
            assert hashlib.sha256(z.read(root + rel)).hexdigest() == digest, rel
        summary = json.loads(z.read(root + "summary.json"))
        if kind == "m5_m6":
            assert summary["overall_status"] == "completed" and not summary["errors"]
            assert summary["cpu_only_enforced"] is True
            assert summary["steps"]["m5_gguf_header_geometry"]["eight_layers_mib"] == 3456.0
            assert summary["steps"]["m5_llama_source_check"]["fetched"] == 4
            assert summary["steps"]["m5_llama_source_check"]["matches_0_to_n_minus_1_confirmed"]
            phases = list(csv.DictReader(io.StringIO(z.read(root + "m6_phase_analysis.csv").decode())))
            assert {r["run"] for r in phases} == {"M2_Arm_A", "M2_Arm_B", "M3_Arm_A"}
            assert {r["prompt_tokens"] for r in phases if r["run"].startswith("M2")} == {"74"}
            assert {r["prompt_tokens"] for r in phases if r["run"].startswith("M3")} == {"299"}
        else:
            assert summary["protocol_sha256"] == PROTOCOL
            assert summary["run_error"] is None
            repeat_name = next(n for n in z.namelist() if n.endswith("_repeats.csv"))
            repeats = list(csv.DictReader(io.StringIO(z.read(repeat_name).decode())))
            for arm, data in summary["arms"].items():
                assert data["status"] == "passed" and data["exit_code"] == 0
                measured = [r for r in repeats if r["arm"] == arm and r["label"] == "measured"]
                assert len(measured) == 3 and all(r["ok"] == "True" for r in measured)
                assert all(int(r["prompt_tokens"]) == 74 and int(r["output_tokens"]) == 128 for r in measured)
                p, d, vram, n_cpu = EXPECTED[arm]
                assert int(data["n_cpu_moe"]) == n_cpu
                assert statistics.median(float(r["prefill_tps"]) for r in measured) == p
                assert statistics.median(float(r["decode_tps"]) for r in measured) == d
                assert data["peak_vram_mib"] == vram
                assert data["median_prefill_tps"] == p and data["median_decode_tps"] == d
            placement_name = next(n for n in z.namelist() if n.endswith("_placement.json"))
            placement = json.loads(z.read(placement_name))
            for arm in summary["arms"]:
                buf = placement[arm]["buffer_summary_lines"]
                assert any("CUDA0 model buffer size" in line and
                           ("16405.46" if summary["arms"][arm]["n_cpu_moe"] else "19861.46") in line
                           for line in buf), (path, arm, "CUDA0")
                if summary["arms"][arm]["n_cpu_moe"] == 8:
                    log_name = next(n for n in z.namelist() if n.endswith("llama_server_" + arm + ".log"))
                    log_lines = z.read(log_name).decode(errors="replace").splitlines()
                    tensors = set()
                    for line in log_lines:
                        if "buffer type overridden to CUDA_Host" not in line:
                            continue
                        match = re.search(r"blk[.](\\d+)[.]ffn_(up|down|gate)_exps[.]weight", line)
                        if match:
                            tensors.add((int(match.group(1)), match.group(2)))
                    assert tensors == {(layer, group)
                                      for layer in range(8)
                                      for group in ("up", "down", "gate")}, (path, arm, tensors)
        print(f"PASS {kind}: {len(lines)}/{len(lines)} checksums")
        return kind


if __name__ == "__main__":
    assert len(sys.argv) == 4, "Provide the M5/M6, A100 and L4 ZIP paths"
    kinds = [verify_zip(Path(p)) for p in sys.argv[1:]]
    assert set(kinds) == set(REQUIRED), f"Expected all three bundles, got {kinds}"
    print("PASS all three archives and M5/M6 + M7 core checks")
