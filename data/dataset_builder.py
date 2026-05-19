"""CLI tool to build a merged eval_cases.jsonl from all four dataset sources."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import track

app = typer.Typer(help="Build a merged evaluation dataset from all sources.")
console = Console()


@app.command()
def build(
    output: Annotated[Path, typer.Option("--output", "-o", help="Output .jsonl path")] = Path(
        "data/eval_cases.jsonl"
    ),
    sources: Annotated[
        list[str],
        typer.Option("--source", help="Sources to include (nejm_bench|healthbench_pro|medqa|medbullets)"),
    ] = ["nejm_bench", "healthbench_pro", "medqa", "medbullets"],
    after_date: Annotated[
        str | None, typer.Option("--after-date", help="ISO date filter for NEJM-Bench")
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", help="Max cases per source (for quick testing)")
    ] = None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    total = 0

    with output.open("w") as fh:
        for source in sources:
            console.print(f"[cyan]Loading {source}...[/cyan]")
            try:
                cases = _iter_source(source, after_date)
                written = 0
                for case in cases:
                    fh.write(json.dumps(case) + "\n")
                    written += 1
                    total += 1
                    if limit and written >= limit:
                        break
                console.print(f"  [green]✓ {written} cases[/green]")
            except Exception as exc:
                console.print(f"  [red]✗ failed: {exc}[/red]")

    console.print(f"\n[bold green]Done — {total} cases written to {output}[/bold green]")


def _iter_source(source: str, after_date: str | None):
    if source == "nejm_bench":
        from data.loaders.nejm_bench import load
        return load(after_date=after_date)
    elif source == "healthbench_pro":
        from data.loaders.healthbench_pro import load
        return load()
    elif source == "medqa":
        from data.loaders.medqa import load
        return load()
    elif source == "medbullets":
        from data.loaders.medbullets import load
        return load()
    else:
        raise ValueError(f"Unknown source: {source!r}")


if __name__ == "__main__":
    app()
