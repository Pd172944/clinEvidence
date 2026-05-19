"""CLI entry point for running evaluations."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import jsonlines
import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

load_dotenv()

app = typer.Typer(help="Run static or agentic agent evaluation.")
console = Console()


@app.command()
def main(
    agent: Annotated[str, typer.Option("--agent", help="static | agentic")] = "static",
    model: Annotated[str, typer.Option("--model")] = "claude-sonnet-4-6",
    dataset: Annotated[Path, typer.Option("--dataset")] = Path("data/eval_cases.jsonl"),
    dry_run: Annotated[int | None, typer.Option("--dry-run", help="Run only first N cases")] = None,
    concurrency: Annotated[int, typer.Option("--concurrency")] = 4,
    after_date: Annotated[
        str | None, typer.Option("--after-date", help="ISO date — filter NEJM cases to post-cutoff")
    ] = None,
    guideline_sensitive_only: Annotated[
        bool, typer.Option("--guideline-sensitive-only/--no-guideline-sensitive-only")
    ] = False,
    source_filter: Annotated[
        str | None, typer.Option("--source", help="Filter to one source (e.g. nejm_bench)")
    ] = None,
) -> None:
    if not dataset.exists():
        console.print(f"[red]Dataset not found: {dataset}[/red]")
        raise typer.Exit(1)

    cases = _load_cases(dataset, after_date, guideline_sensitive_only, source_filter)
    if dry_run:
        cases = cases[:dry_run]

    if not cases:
        console.print("[yellow]No cases matched filters.[/yellow]")
        raise typer.Exit(0)

    run_dir = _make_run_dir(model, agent)
    _write_config(run_dir, agent, model, dataset, len(cases), dry_run, after_date, guideline_sensitive_only)

    console.print(f"[bold]Running {len(cases)} cases with [cyan]{agent}[/cyan] agent ({model})[/bold]")
    console.print(f"Results → {run_dir}")

    results = asyncio.run(_run_all(cases, agent, model, concurrency))

    out_path = run_dir / "predictions.jsonl"
    with jsonlines.open(out_path, mode="w") as writer:
        for r in results:
            writer.write(r)

    n_correct = sum(1 for r in results if r.get("correct"))
    n_errors = sum(1 for r in results if r.get("error"))
    mcq_total = sum(1 for r in results if not r.get("is_open_ended"))
    console.print(
        f"\n[bold green]Done![/bold green]  "
        f"Accuracy: {n_correct}/{mcq_total}   Errors: {n_errors}   "
        f"Output: {out_path}"
    )


def _load_cases(
    path: Path,
    after_date: str | None,
    guideline_only: bool,
    source: str | None,
) -> list[dict]:
    cases = []
    with jsonlines.open(path) as reader:
        for case in reader:
            if after_date and case.get("date_published") and case["date_published"] < after_date:
                continue
            if guideline_only and not case.get("guideline_sensitive"):
                continue
            if source and case.get("source") != source:
                continue
            cases.append(case)
    return cases


def _make_run_dir(model: str, agent: str) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_model = model.replace("/", "_").replace(":", "_")
    run_dir = Path("results") / f"{safe_model}_{agent}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _write_config(
    run_dir: Path,
    agent: str,
    model: str,
    dataset: Path,
    n_cases: int,
    dry_run: int | None,
    after_date: str | None,
    guideline_only: bool,
) -> None:
    config = {
        "agent": agent,
        "model": model,
        "dataset": str(dataset),
        "n_cases": n_cases,
        "dry_run": dry_run,
        "after_date": after_date,
        "guideline_sensitive_only": guideline_only,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))


def _make_agent(agent_type: str, model: str):
    """Instantiate the right agent class based on agent_type and model name."""
    if agent_type == "agentic":
        from agents.agentic.loop import AgenticAgent
        return AgenticAgent(model)
    # Static — pick provider by model name prefix
    if model.startswith(("gpt-", "o1", "o3", "o4")):
        from agents.openai_static_agent import OpenAIStaticAgent
        return OpenAIStaticAgent(model)
    from agents.static_agent import StaticAgent
    return StaticAgent(model)


async def _run_all(cases: list[dict], agent_type: str, model: str, concurrency: int) -> list[dict]:
    agent = _make_agent(agent_type, model)
    semaphore = asyncio.Semaphore(concurrency)

    async def _run_one(case: dict) -> dict:
        async with semaphore:
            resp = await agent.run(case)
            result = resp.to_dict()
            # Carry through case metadata needed for subset analysis
            result["gold_answer"] = case.get("gold_answer", "")
            result["is_open_ended"] = case.get("is_open_ended", False)
            result["guideline_sensitive"] = case.get("guideline_sensitive", False)
            result["cutoff_risk"] = case.get("cutoff_risk", "low")
            result["source"] = case.get("source", "")
            result["specialty"] = case.get("specialty", "")
            result["date_published"] = case.get("date_published", "")
            if not case.get("is_open_ended"):
                result["correct"] = (
                    result["response"].strip().upper() == case.get("gold_answer", "").strip().upper()
                )
            return result

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Evaluating...", total=len(cases))
        tasks = [_run_one(c) for c in cases]
        results = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
            progress.advance(task)

    return results


if __name__ == "__main__":
    app()
