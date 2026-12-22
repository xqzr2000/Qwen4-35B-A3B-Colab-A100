"""Recompute the M2 comparison from saved files using only the standard library."""

import csv
import hashlib
import json
from datetime import datetime
from math import isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def check_profile(profile, calls, samples):
    schedule = [(r["label"], r["rep_index"]) for r in calls]
    check(schedule == [("warmup", 1), ("measured", 1), ("measured", 2), ("measured", 3)],
          f"Unexpected request order for {profile}")
    for row in calls:
        check(row["ok"] and row["http_status"] == 200 and row["assistant_content"],
              f"Failed request in {profile}")
        t = row["timings"]
        for name, metric in [("prompt", "prefill_tps"), ("predicted", "decode_tps")]:
            rate = 1000 * t[name + "_n"] / t[name + "_ms"]
            check(round(rate, 2) == row[metric], f"{profile} {metric} mismatch")
        steps = t["predicted_n"] - 1
        check(isclose(1000 * steps / t["predicted_ms"], t["predicted_per_second"]),
              f"{profile} server decode rate mismatch")

    measured = calls[1:]
    rss = "process_rss_mib"
    peak = max(samples, key=lambda s: float(s[rss] or 0))
    active = [float(s[rss]) for s in samples if s["phase"].startswith("measured_")]
    server_rate = median(r["timings"]["predicted_per_second"] for r in measured)
    print(f"{profile}  server {server_rate:.2f} tok/s  |  max RSS {peak[rss]} MiB "
          f"({peak['phase']})  |  measured max RSS {max(active):.2f} MiB")
    return {
        "condition": profile,
        "measured_ok_count": len(measured),
        **{"median_" + k: round(median(r[k] for r in measured), 2)
           for k in ("decode_tps", "prefill_tps", "wall_seconds")},
        "highest_sampled_gpu_vram_mib": max(float(s["gpu_vram_used_mib"]) for s in samples),
        "highest_sampled_process_rss_mib": float(peak[rss]),
        "lowest_sampled_host_mem_avail_gib": round(min(float(s["host_mem_available_gib"])
                                                      for s in samples), 2),
    }


def main():
    hashes = (ROOT / "checksums.txt").read_text().splitlines()
    check(len(hashes) == 12, "Expected 12 original checksums")
    for entry in hashes:
        digest, name = entry.split(maxsplit=1)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)

    manifest = read_json("run_manifest.json")
    summary = read_json("m2_summary.json")
    calls = [json.loads(line) for line in
             (ROOT / "transcripts/m2_transcripts.jsonl").read_text(encoding="utf-8").splitlines()]
    with (ROOT / "telemetry/telemetry.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    times = [datetime.fromisoformat(s["timestamp_utc"]) for s in rows]
    cadence = median((b - a).total_seconds() for a, b in zip(times, times[1:]))
    check(manifest["telemetry_summary"] == {"sample_count": len(rows),
                                           "median_cadence_sec": round(cadence, 3)}, "Telemetry mismatch")
    check([r["condition"] for r in calls] == list("AAAABBBB"), "Unexpected profile order")
    for profile in "AB":
        result = check_profile(profile, [r for r in calls if r["condition"] == profile],
                               [s for s in rows if s["condition"] == profile])
        check(result == summary[profile], f"{profile} summary mismatch")
    for key, delta in summary["B_minus_A"].items():
        check(round(summary["B"][key] - summary["A"][key], 2) == delta, key)
    print(f"Verified {len(hashes)} checksums, {len(calls)} calls, {len(rows)} samples and the saved summary.")


if __name__ == "__main__":
    main()
