"""CLI tool to compare static vs. agentic run results and print a comparison table."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import jsonlines
import typer
from rich.console import Console
from rich.table import Table

from eval.metrics import technical, calibration

app = typer.Typer(help="Score and compare static vs. agentic run results.")
console = Console()


@app.command()
def main(
    static_run: Annotated[Path, typer.Option("--static-run")],
    agentic_run: Annotated[Path, typer.Option("--agentic-run")],
    validate_dois: Annotated[
        bool,
        typer.Option("--validate-dois/--no-validate-dois", help="Resolve DOIs via CrossRef"),
    ] = True,
) -> None:
    static_preds = _load(static_run / "predictions.jsonl")
    agentic_preds = _load(agentic_run / "predictions.jsonl")

    if validate_dois:
        console.print("[cyan]Validating DOIs via CrossRef...[/cyan]")
        agentic_preds = asyncio.run(_enrich_dois(agentic_preds))
        static_preds = asyncio.run(_enrich_dois(static_preds))

    _print_comparison(static_preds, agentic_preds)
    _print_calibration(static_preds, agentic_preds)
    _print_guideline_subset(static_preds, agentic_preds)


def _load(path: Path) -> list[dict]:
    if not path.exists():
        console.print(f"[red]File not found: {path}[/red]")
        raise typer.Exit(1)
    with jsonlines.open(path) as reader:
        return list(reader)


async def _enrich_dois(preds: list[dict]) -> list[dict]:
    from agents.agentic.tools.doi_validator import validate

    for pred in preds:
        for cite in pred.get("citations") or []:
            if cite.get("doi") and cite.get("doi_valid") is None:
                result = await validate(cite["doi"])
                cite["doi_valid"] = result["valid"]
    return preds


def _print_comparison(static: list[dict], agentic: list[dict]) -> None:
    s = technical.summarize(static)
    a = technical.summarize(agentic)

    table = Table(title="Technical Metrics Comparison", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Static", justify="right")
    table.add_column("Agentic", justify="right")
    table.add_column("Δ", justify="right")

    def _fmt(v) -> str:
        if v != v:  # nan
            return "—"
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v)

    def _delta(sv, av) -> str:
        if sv != sv or av != av:
            return "—"
        delta = av - sv
        color = "green" if delta > 0 else ("red" if delta < 0 else "white")
        return f"[{color}]{delta:+.3f}[/{color}]"

    rows = [
        ("N cases", s["n"], a["n"]),
        ("Accuracy", s["accuracy"], a["accuracy"]),
        ("DOI Validity Rate", s["doi_validity_rate"], a["doi_validity_rate"]),
        ("Hallucination Rate", s["hallucination_rate"], a["hallucination_rate"]),
        ("Citation Sentence Match", s["citation_sentence_match_rate"], a["citation_sentence_match_rate"]),
    ]

    for label, sv, av in rows:
        table.add_row(label, _fmt(sv), _fmt(av), _delta(sv, av) if isinstance(sv, float) else "—")

    console.print(table)


def _print_calibration(static: list[dict], agentic: list[dict]) -> None:
    sc = calibration.calibration_score(static)
    ac = calibration.calibration_score(agentic)

    table = Table(title="Calibration Metrics", show_header=True, header_style="bold magenta")
    table.add_column("Metric")
    table.add_column("Static", justify="right")
    table.add_column("Agentic", justify="right")

    def _fmt(v) -> str:
        if v != v:
            return "—"
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v)

    for key in ["contested_cases", "appropriate_uncertainty", "false_certainty", "unnecessary_uncertainty"]:
        table.add_row(key, _fmt(sc.get(key, float("nan"))), _fmt(ac.get(key, float("nan"))))

    console.print(table)


def _print_guideline_subset(static: list[dict], agentic: list[dict]) -> None:
    s_gs = [p for p in static if p.get("guideline_sensitive")]
    a_gs = [p for p in agentic if p.get("guideline_sensitive")]

    if not s_gs and not a_gs:
        console.print("[yellow]No guideline-sensitive cases in either run.[/yellow]")
        return

    s = technical.summarize(s_gs)
    a = technical.summarize(a_gs)

    table = Table(
        title="Guideline-Sensitive Subset", show_header=True, header_style="bold yellow"
    )
    table.add_column("Metric")
    table.add_column("Static", justify="right")
    table.add_column("Agentic", justify="right")

    def _fmt(v) -> str:
        if v != v:
            return "—"
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    table.add_row("N cases", str(s["n"]), str(a["n"]))
    table.add_row("Accuracy", _fmt(s["accuracy"]), _fmt(a["accuracy"]))
    table.add_row("DOI Validity Rate", _fmt(s["doi_validity_rate"]), _fmt(a["doi_validity_rate"]))

    console.print(table)


if __name__ == "__main__":
    app()
