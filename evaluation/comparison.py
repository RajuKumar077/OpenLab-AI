"""Side-by-side comparison of two generation results."""

from core.model_metadata import GenerationResult
from evaluation.metrics import response_stats, tokens_per_second


def describe_comparison(a: GenerationResult, b: GenerationResult, label_a: str, label_b: str) -> str:
    """Markdown summary of speed, throughput and length for two results."""
    lines = ["### Comparison"]

    if a.latency_s == b.latency_s:
        lines.append(f"- **Speed:** both took {a.latency_s:.2f} s.")
    else:
        fast, slow, fast_label = (a, b, label_a) if a.latency_s < b.latency_s else (b, a, label_b)
        ratio = f", {slow.latency_s / fast.latency_s:.1f}× faster" if fast.latency_s > 0 else ""
        lines.append(f"- **Faster:** {fast_label} ({fast.latency_s:.2f} s vs {slow.latency_s:.2f} s{ratio}).")

    tps_a = tokens_per_second(a.latency_s, a.completion_tokens)
    tps_b = tokens_per_second(b.latency_s, b.completion_tokens)
    if tps_a is not None and tps_b is not None:
        lines.append(f"- **Throughput:** {tps_a:.1f} tok/s vs {tps_b:.1f} tok/s.")
    else:
        lines.append("- **Throughput:** unavailable (a provider did not report token counts).")

    words_a = response_stats(a.text)["words"]
    words_b = response_stats(b.text)["words"]
    lines.append(f"- **Length:** {words_a} words vs {words_b} words.")

    lines.append(
        "\n*Latency includes model load time on a model's first run, so repeat the comparison "
        "for a fair speed reading. Judge quality yourself using the rating controls below.*"
    )
    return "\n".join(lines)
