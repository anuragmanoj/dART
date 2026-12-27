#!/usr/bin/env python3
"""Reproducible benchmark and parity harness for dART (Rust CLI vs pure Python)."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MASK64 = (1 << 64) - 1


class SplitMix64:
    """Bit-exact Python mirror of the Rust SplitMix64 generator."""

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))


class DartCliAdapter:
    """Thin wrapper around the compiled `dart` binary JSON interface."""

    def __init__(self, binary_path: str | Path) -> None:
        self.binary_path = Path(binary_path).resolve()

    def _run_json(self, subcommand: str, payload: dict[str, Any]) -> dict[str, Any]:
        proc = subprocess.run(
            [str(self.binary_path), subcommand, "--json"],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(proc.stdout)

    def train(
        self,
        mode: str,
        patterns: list[list[float]] | list[list[int]],
        config: dict[str, Any],
        threads: int = 1,
        min_categories_per_shard: int = 16,
    ) -> dict[str, Any]:
        """Run `dart train --json` on the supplied patterns."""
        return self._run_json(
            "train",
            {
                "mode": mode,
                "config": config,
                "threads": threads,
                "min_categories_per_shard": min_categories_per_shard,
                "patterns": patterns,
            },
        )

    def predict(
        self,
        mode: str,
        patterns: list[list[float]] | list[list[int]],
        config: dict[str, Any],
        dim: int,
        categories: list[dict[str, Any]],
        threads: int = 1,
    ) -> dict[str, Any]:
        """Run `dart predict --json` against persisted categories."""
        return self._run_json(
            "predict",
            {
                "mode": mode,
                "config": config,
                "dim": dim,
                "categories": categories,
                "threads": threads,
                "patterns": patterns,
            },
        )


def _sum_ltr(values: list[float]) -> float:
    """Plain left-to-right IEEE-754 accumulation matching Rust iterator sum()."""
    acc = 0.0
    for value in values:
        acc += value
    return acc


def _match_ratio(and_norm: float, input_norm: float, weight_norm: float) -> float:
    if input_norm == 0.0:
        return 1.0 if weight_norm == 0.0 else 0.0
    return and_norm / input_norm


def _ranks_higher(score_a: float, id_a: int, score_b: float, id_b: int) -> bool:
    return score_a > score_b or (score_a == score_b and id_a < id_b)


def _percentile_us(sorted_vals: list[float], pct: int) -> float:
    if not sorted_vals:
        return 0.0
    idx = ((len(sorted_vals) - 1) * pct) // 100
    return sorted_vals[idx]


class PythonArtBaseline:
    """Pure-Python reference implementation of ART-1 and complement-coded Fuzzy ART."""

    def __init__(self, config: dict[str, Any], mode: str) -> None:
        self.vigilance = float(config["vigilance"])
        self.alpha = float(config["choice_alpha"])
        self.learning_rate = float(config["learning_rate"])
        self.max_categories = int(config["max_categories"])
        self.mode = mode
        self.weights: list[list[float]] = []

    def _encode(self, pattern: list[float] | list[int]) -> list[float]:
        if self.mode == "art1":
            return [float(v) for v in pattern]
        raw = [float(v) for v in pattern]
        return raw + [1.0 - v for v in raw]

    def _select_winner(self, vec: list[float]) -> tuple[int | None, float, int]:
        if not self.weights:
            return None, 1.0, 0
        input_norm = _sum_ltr(vec)
        scores: list[tuple[float, int]] = []
        best: tuple[int, float, float] | None = None
        for cid, weight in enumerate(self.weights):
            and_norm = 0.0
            w_norm = 0.0
            for a, b in zip(vec, weight):
                and_norm += a if a < b else b
                w_norm += b
            choice = and_norm / (self.alpha + w_norm)
            m_score = _match_ratio(and_norm, input_norm, w_norm)
            scores.append((choice, cid))
            if m_score >= self.vigilance:
                if best is None or _ranks_higher(choice, cid, best[1], best[0]):
                    best = (cid, choice, m_score)
        if best is None:
            return None, 1.0, len(self.weights)
        win_id, win_choice, win_match = best
        resets = sum(
            1 for s, cid in scores if _ranks_higher(s, cid, win_choice, win_id)
        )
        return win_id, win_match, resets

    def train_all(
        self, patterns: list[list[float]] | list[list[int]]
    ) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        latencies_us: list[float] = []
        t_start = time.perf_counter()
        for pat in patterns:
            vec = self._encode(pat)
            t0 = time.perf_counter()
            win_id, m_score, resets = self._select_winner(vec)
            if win_id is None:
                if len(self.weights) >= self.max_categories:
                    raise RuntimeError("category capacity exceeded")
                cid = len(self.weights)
                self.weights.append(vec)
                results.append(
                    {
                        "category_id": cid,
                        "is_new": True,
                        "match_score": 1.0,
                        "reset_count": resets,
                    }
                )
            else:
                w = self.weights[win_id]
                if self.learning_rate == 1.0:
                    self.weights[win_id] = [a if a < b else b for a, b in zip(vec, w)]
                else:
                    retain = 1.0 - self.learning_rate
                    self.weights[win_id] = [
                        self.learning_rate * (a if a < b else b) + retain * b
                        for a, b in zip(vec, w)
                    ]
                results.append(
                    {
                        "category_id": win_id,
                        "is_new": False,
                        "match_score": m_score,
                        "reset_count": resets,
                    }
                )
            latencies_us.append((time.perf_counter() - t0) * 1_000_000.0)
        elapsed_us = (time.perf_counter() - t_start) * 1_000_000.0
        sorted_lats = sorted(latencies_us)
        return {
            "category_count": len(self.weights),
            "results": results,
            "assignments": [r["category_id"] for r in results],
            "timing": {
                "elapsed_us": elapsed_us,
                "p50_us": _percentile_us(sorted_lats, 50),
                "p99_us": _percentile_us(sorted_lats, 99),
                "patterns_per_sec": (
                    len(patterns) * 1_000_000.0 / elapsed_us if elapsed_us > 0 else 0.0
                ),
            },
        }

    def predict_all(
        self, patterns: list[list[float]] | list[list[int]]
    ) -> dict[str, Any]:
        assignments: list[int | None] = []
        t_start = time.perf_counter()
        for pat in patterns:
            vec = self._encode(pat)
            win_id, _, _ = self._select_winner(vec)
            assignments.append(win_id)
        elapsed_us = (time.perf_counter() - t_start) * 1_000_000.0
        return {
            "assignments": assignments,
            "timing": {
                "elapsed_us": elapsed_us,
                "patterns_per_sec": (
                    len(patterns) * 1_000_000.0 / elapsed_us if elapsed_us > 0 else 0.0
                ),
            },
        }


def generate_patterns(
    mode: str, count: int, dim: int, seed: int
) -> list[list[int]] | list[list[float]]:
    rng = SplitMix64(seed)
    if mode == "art1":
        return [[rng.next_u64() & 1 for _ in range(dim)] for _ in range(count)]
    return [[rng.next_f64() for _ in range(dim)] for _ in range(count)]


def compute_match_rate(
    ref_results: list[dict[str, Any]], cand_results: list[dict[str, Any]]
) -> float:
    if len(ref_results) != len(cand_results) or not ref_results:
        return 0.0
    matches = sum(
        1
        for a, b in zip(ref_results, cand_results)
        if a["category_id"] == b["category_id"]
        and a["is_new"] == b["is_new"]
        and a["reset_count"] == b["reset_count"]
    )
    return matches / len(ref_results)


def benchmark_mode(
    adapter: DartCliAdapter,
    mode: str,
    count: int,
    dim: int,
    config: dict[str, Any],
    threads: int,
    min_shard: int,
) -> dict[str, Any]:
    patterns = generate_patterns(mode, count, dim, int(config["seed"]))

    py_model = PythonArtBaseline(config, mode)
    py_train = py_model.train_all(patterns)
    py_pred = py_model.predict_all(patterns)

    rs1_train = adapter.train(mode, patterns, config, threads=1, min_categories_per_shard=min_shard)
    rsn_train = adapter.train(
        mode, patterns, config, threads=threads, min_categories_per_shard=min_shard
    )

    encoded_dim = int(rs1_train["dim"])
    cats = rs1_train["categories"]
    rs1_pred = adapter.predict(mode, patterns, config, encoded_dim, cats, threads=1)
    rsn_pred = adapter.predict(mode, patterns, config, encoded_dim, cats, threads=threads)

    parity_py_rs1 = compute_match_rate(py_train["results"], rs1_train["results"])
    parity_rs1_rsn = compute_match_rate(rs1_train["results"], rsn_train["results"])
    pred_parity_py_rs1 = (
        sum(a == b for a, b in zip(py_pred["assignments"], rs1_pred["assignments"])) / count
    )
    pred_parity_rs1_rsn = (
        sum(a == b for a, b in zip(rs1_pred["assignments"], rsn_pred["assignments"])) / count
    )

    return {
        "mode": mode,
        "categories": rs1_train["category_count"],
        "train": {
            "python": py_train["timing"],
            "rust_1t": rs1_train["timing"],
            f"rust_{threads}t": rsn_train["timing"],
        },
        "predict": {
            "python": py_pred["timing"],
            "rust_1t": rs1_pred["timing"],
            f"rust_{threads}t": rsn_pred["timing"],
        },
        "parity": {
            "train_py_vs_rust_1t": parity_py_rs1,
            f"train_rust_1t_vs_{threads}t": parity_rs1_rsn,
            "predict_py_vs_rust_1t": pred_parity_py_rs1,
            f"predict_rust_1t_vs_{threads}t": pred_parity_rs1_rsn,
        },
        "speedup_train_1t_vs_python": (
            rs1_train["timing"]["patterns_per_sec"] / py_train["timing"]["patterns_per_sec"]
            if py_train["timing"]["patterns_per_sec"] > 0
            else 0.0
        ),
        "speedup_predict_mt_vs_python": (
            rsn_pred["timing"]["patterns_per_sec"] / py_pred["timing"]["patterns_per_sec"]
            if py_pred["timing"]["patterns_per_sec"] > 0
            else 0.0
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    params = report["parameters"]
    threads = params["threads"]
    lines = [
        "# dART Benchmark Results",
        "",
        f"- Patterns: `{params['patterns']}`, Dimension: `{params['dim']}`, "
        f"Vigilance: `{params['vigilance']}`, Alpha: `{params['alpha']}`, "
        f"Learning rate: `{params['learning_rate']}`, Seed: `{params['seed']}`, "
        f"Threads: `{threads}`",
        f"- Platform: `{report['platform']}` | Python: `{report['python_version']}`",
        "",
        "| Mode | Stage | Impl | Patterns/s | p50 (µs) | p99 (µs) | Cats |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for entry in report["modes"]:
        mode = entry["mode"]
        cats = entry["categories"]
        for label, key in [("Python", "python"), ("Rust 1T", "rust_1t"), (f"Rust {threads}T", f"rust_{threads}t")]:
            t = entry["train"][key]
            lines.append(
                f"| {mode} | train | {label} | {t['patterns_per_sec']:,.1f} | "
                f"{t['p50_us']:.2f} | {t['p99_us']:.2f} | {cats} |"
            )
        for label, key in [("Python", "python"), ("Rust 1T", "rust_1t"), (f"Rust {threads}T", f"rust_{threads}t")]:
            p = entry["predict"][key]
            lines.append(
                f"| {mode} | predict | {label} | {p['patterns_per_sec']:,.1f} | — | — | {cats} |"
            )
    lines.extend(["", "## Parity Verification", ""])
    for entry in report["modes"]:
        par = entry["parity"]
        lines.append(
            f"- **{entry['mode']}**: train py/1T=`{par['train_py_vs_rust_1t']:.4f}`, "
            f"train 1T/{threads}T=`{par[f'train_rust_1t_vs_{threads}t']:.4f}`, "
            f"predict py/1T=`{par['predict_py_vs_rust_1t']:.4f}`, "
            f"predict 1T/{threads}T=`{par[f'predict_rust_1t_vs_{threads}t']:.4f}`"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark and verify dART Rust CLI vs Python baseline.")
    parser.add_argument("--patterns", type=int, default=2000)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--vigilance", type=float, default=0.75)
    parser.add_argument("--alpha", type=float, default=0.001)
    parser.add_argument("--learning-rate", type=float, default=1.0)
    parser.add_argument("--max-categories", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-shard", type=int, default=16)
    parser.add_argument("--binary", type=Path, default=Path("target/release/dart"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args()

    if not args.binary.exists():
        subprocess.run(["cargo", "build", "--release"], check=True)

    adapter = DartCliAdapter(args.binary)
    config = {
        "vigilance": args.vigilance,
        "choice_alpha": args.alpha,
        "learning_rate": args.learning_rate,
        "max_categories": args.max_categories,
        "seed": args.seed,
    }
    modes = [
        benchmark_mode(adapter, mode, args.patterns, args.dim, config, args.threads, args.min_shard)
        for mode in ("art1", "fuzzy")
    ]
    report = {
        "parameters": {
            "patterns": args.patterns,
            "dim": args.dim,
            "vigilance": args.vigilance,
            "alpha": args.alpha,
            "learning_rate": args.learning_rate,
            "max_categories": args.max_categories,
            "seed": args.seed,
            "threads": args.threads,
            "min_shard": args.min_shard,
        },
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "modes": modes,
    }
    md = render_markdown(report)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")

    print(md)
    if args.verify:
        for entry in modes:
            for k, rate in entry["parity"].items():
                if rate != 1.0:
                    print(f"PARITY FAILURE: {entry['mode']} {k} = {rate}", file=sys.stderr)
                    return 1
        print("PARITY VERIFIED: 100.0% exact match across all modes and thread counts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
