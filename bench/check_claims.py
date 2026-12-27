"""Recompute the README's headline table from results/*.json. No GPU needed.

Prints each row and exits with status 1 if the README does not contain it.

Usage: python -m bench.check_claims
"""
import json
import sys

from .common import ROOT


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def by_variant(name: str) -> dict:
    return {r["variant"]: r for r in load(name)["results"]}


def decode_tok_s(row: dict) -> float:
    return next(t["tokens_per_s_avg"] for t in row["tests"] if t["test"] == "tg128")


def headline_rows() -> list[str]:
    thr, lat = by_variant("throughput_cuda"), by_variant("latency_cuda")
    ppl, energy = by_variant("perplexity_cuda"), by_variant("energy")
    f16, q4 = "F16", "Q4_K_M"

    def net(v: str) -> int:
        return thr[v]["peak_vram_mib"] - thr[v]["baseline_vram_mib"]

    def level(v: str, concurrency: int) -> dict:
        return next(x for x in lat[v]["levels"] if x["concurrency"] == concurrency)

    def change(new: float, old: float) -> str:
        return f"{(new / old - 1) * 100:+.0f}%"

    decode = decode_tok_s(thr[f16]), decode_tok_s(thr[q4])
    peak = thr[f16]["peak_vram_mib"], thr[q4]["peak_vram_mib"]
    itl = [level(v, 1)["itl_ms"]["p50"] for v in (f16, q4)]
    agg = [level(v, 4)["aggregate_tokens_per_s"] for v in (f16, q4)]
    mj = [energy[v]["mj_per_token"] for v in (f16, q4)]
    p = ppl[f16]["ppl"], ppl[q4]["ppl"]
    return [
        f"| Decode, tok/s (tg128) | {decode[0]} | {decode[1]} | {decode[1] / decode[0]:.1f}x |",
        f"| Peak VRAM, whole GPU, MiB | {peak[0]} | {peak[1]} | {change(peak[1], peak[0])} |",
        f"| Peak VRAM minus desktop use, MiB | {net(f16)} | {net(q4)} | {change(net(q4), net(f16))} |",
        f"| Perplexity, wikitext-2 | {p[0]} | {p[1]} | {change(p[1], p[0])} |",
        f"| Inter-token latency p50, 1 client, ms | {itl[0]} | {itl[1]} | {change(itl[1], itl[0])} |",
        f"| Total tok/s, 4 clients | {agg[0]} | {agg[1]} | {agg[1] / agg[0]:.1f}x |",
        f"| Energy, mJ per token | {mj[0]} | {mj[1]} | {change(mj[1], mj[0])} |",
    ]


def main() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    missing = 0
    for row in headline_rows():
        found = row in readme
        missing += not found
        print(f"{'ok     ' if found else 'MISSING'} {row}")
    if missing:
        sys.exit(f"{missing} row(s) in README.md do not match results/*.json")


if __name__ == "__main__":
    main()
