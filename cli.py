#!/usr/bin/env python3
"""
AI Feature Detector — CLI Interface

Rich terminal output for scanning codebases directly from the command line.

Usage:
  python cli.py                                  ← interactive prompt
  python cli.py /path/to/codebase
  python cli.py https://github.com/user/repo
  python cli.py /path/to/codebase --json
  python cli.py /path/to/codebase --verbose
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import shutil
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.tree import Tree
from rich import box

from scanner.engine import run_scan
from scanner.models import Confidence, ScanReport, FileBucket

console = Console()


# ── Verdict banner ───────────────────────────────────────────────────────────

def _render_verdict(report: ScanReport) -> None:
    """Print the big verdict banner."""
    v = report.verdict

    if v.ai_detected:
        conf_color = {
            Confidence.HIGH: "red",
            Confidence.MEDIUM: "yellow",
            Confidence.LOW: "cyan",
        }.get(v.confidence, "white")

        conf_emoji = {
            Confidence.HIGH: "🔴",
            Confidence.MEDIUM: "🟡",
            Confidence.LOW: "🔵",
        }.get(v.confidence, "⚪")

        verdict_text = Text()
        verdict_text.append("AI DETECTED: ", style="bold white")
        verdict_text.append("YES", style=f"bold {conf_color}")
        verdict_text.append(f"\n\n{conf_emoji}  Confidence: ", style="white")
        verdict_text.append(f"{v.confidence.value}", style=f"bold {conf_color}")
        verdict_text.append(f"\n📊  Score: ", style="white")
        verdict_text.append(f"{v.score:.2f}", style="bold white")
        verdict_text.append(f"\n🔍  Detections: ", style="white")
        verdict_text.append(f"{v.total_detections}", style="bold white")
        verdict_text.append(f"\n📁  Files scanned: ", style="white")
        verdict_text.append(f"{report.files_scanned}", style="bold white")
        verdict_text.append(f"\n⏱️   Duration: ", style="white")
        verdict_text.append(f"{report.scan_duration_ms:.0f}ms", style="bold white")

        console.print(Panel(
            verdict_text,
            title="[bold red]⚠️  AI/LLM USAGE DETECTED[/bold red]",
            border_style="red",
            padding=(1, 3),
            expand=False,
        ))
    else:
        verdict_text = Text()
        verdict_text.append("AI DETECTED: ", style="bold white")
        verdict_text.append("NO", style="bold green")
        verdict_text.append(f"\n\n📁  Files scanned: ", style="white")
        verdict_text.append(f"{report.files_scanned}", style="bold white")
        verdict_text.append(f"\n🚫  Files skipped: ", style="white")
        verdict_text.append(f"{report.files_skipped}", style="bold white")
        verdict_text.append(f"\n⏱️   Duration: ", style="white")
        verdict_text.append(f"{report.scan_duration_ms:.0f}ms", style="bold white")

        console.print(Panel(
            verdict_text,
            title="[bold green]✅  NO AI/LLM USAGE DETECTED[/bold green]",
            border_style="green",
            padding=(1, 3),
            expand=False,
        ))

        # ── Cross-validation breakdown ───────────────────────────────────
        console.print()
        console.rule("[bold cyan]🔍 CROSS-VALIDATION BREAKDOWN[/bold cyan]")
        console.print()

        # Step 1: Regex scan result
        regex_text = Text()
        regex_text.append("  STEP 1 │ ", style="bold yellow")
        regex_text.append("Regex Pattern Scan  ", style="bold white")
        regex_text.append("(Layers 1-6)\n", style="dim")
        regex_text.append("         │ ", style="dim yellow")
        regex_text.append("Result: ", style="white")
        regex_text.append("NO MATCHES FOUND", style="bold green")
        regex_text.append(f"\n         │ ", style="dim yellow")
        regex_text.append(f"Scanned {report.files_scanned} file(s) across 6 detection layers", style="dim")
        regex_text.append(f"\n         │ ", style="dim yellow")
        regex_text.append("Dependencies · Imports · Config · URLs · Behavioral · Model Loading", style="dim")
        console.print(regex_text)
        console.print()

        # Step 2: LLM fallback result
        llm_text = Text()
        llm_text.append("  STEP 2 │ ", style="bold magenta")
        llm_text.append("LLM Deep Scan  ", style="bold white")
        llm_text.append("(Ollama Fallback)\n", style="dim")

        if report.llm_fallback_triggered:
            llm_text.append("         │ ", style="dim magenta")
            llm_text.append("Status: ", style="white")

            if report.llm_fallback_ollama_reachable:
                llm_text.append("COMPLETED", style="bold green")
                llm_text.append(f"\n         │ ", style="dim magenta")
                llm_text.append(f"Files analyzed by LLM: ", style="white")
                llm_text.append(f"{report.llm_fallback_files_scanned}", style="bold white")
                llm_text.append(f"\n         │ ", style="dim magenta")
                llm_text.append("Result: ", style="white")
                if report.verdict.ai_detected:
                    llm_text.append("AI USAGE FOUND BY LLM", style="bold red")
                else:
                    llm_text.append("NO AI USAGE DETECTED", style="bold green")
                llm_text.append(f"\n         │ ", style="dim magenta")
                llm_text.append("✓ Cross-validated: Regex + LLM both confirm clean", style="bold green")
            else:
                llm_text.append("SKIPPED", style="bold yellow")
                llm_text.append(f"\n         │ ", style="dim magenta")
                llm_text.append("Ollama server not reachable at localhost:11434", style="yellow")
                llm_text.append(f"\n         │ ", style="dim magenta")
                llm_text.append("Run ", style="dim")
                llm_text.append("ollama serve", style="bold cyan")
                llm_text.append(" to enable LLM cross-validation", style="dim")
        else:
            llm_text.append("         │ ", style="dim magenta")
            llm_text.append("Status: ", style="white")
            llm_text.append("NOT TRIGGERED", style="dim")
            llm_text.append(" (regex detections were found)", style="dim")

        console.print(llm_text)
        console.print()


# ── Detection details table ──────────────────────────────────────────────────

def _render_detections(report: ScanReport) -> None:
    """Print the detection details as a rich table."""
    if not report.detections:
        return

    console.print("\n")
    console.rule("[bold cyan]📋 DETECTION DETAILS[/bold cyan]")
    console.print()

    table = Table(
        box=box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
        border_style="dim",
        padding=(0, 1),
        expand=True,
    )
    table.add_column("#", style="dim", width=4, justify="right")
    table.add_column("File", style="cyan", max_width=40)
    table.add_column("Line", style="yellow", width=6, justify="right")
    table.add_column("Function", style="green", max_width=20)
    table.add_column("Type", style="blue", max_width=18)
    table.add_column("Provider", style="magenta", max_width=20)
    table.add_column("Confidence", width=12, justify="center")

    for idx, d in enumerate(report.detections, 1):
        conf_style = {
            Confidence.HIGH: "[bold red]HIGH[/bold red]",
            Confidence.MEDIUM: "[bold yellow]MEDIUM[/bold yellow]",
            Confidence.LOW: "[bold cyan]LOW[/bold cyan]",
        }.get(d.confidence, d.confidence.value)

        # Clickable file link: CMD+click in iTerm2 / VS Code terminal
        abs_path = str((Path(report.root_dir) / d.file_path).resolve())
        file_link = f"[link=file://{abs_path}]{d.file_path}[/link]"

        table.add_row(
            str(idx),
            file_link,
            str(d.line_number),
            d.function_name or "—",
            d.detection_type.value.replace("_", " "),
            d.provider,
            conf_style,
        )

    console.print(table)

    # Evidence snippets
    console.print()
    console.rule("[bold cyan]🔍 EVIDENCE SNIPPETS[/bold cyan]")
    console.print()

    for idx, d in enumerate(report.detections, 1):
        abs_path = str((Path(report.root_dir) / d.file_path).resolve())
        header = (
            f"[bold]#{idx}[/bold] "
            f"[link=file://{abs_path}][cyan]{d.file_path}[/cyan][/link]"
            f":[yellow]{d.line_number}[/yellow]"
        )
        if d.function_name:
            header += f"  [dim]in[/dim] [green]{d.function_name}()[/green]"

        evidence_content = Text()
        evidence_content.append(d.evidence, style="dim")

        if d.llm_reasoning:
            evidence_content.append("\n\n🤖 LLM Analysis:\n", style="bold magenta")
            evidence_content.append(d.llm_reasoning, style="italic white")

        console.print(Panel(
            evidence_content,
            title=header,
            border_style="dim blue" if not d.llm_reasoning else "magenta",
            padding=(0, 2),
        ))


# ── Feature summaries ────────────────────────────────────────────────────────

def _render_features(report: ScanReport) -> None:
    """Print the feature summaries."""
    if not report.feature_summaries:
        return

    console.print("\n")
    console.rule("[bold cyan]🧩 FEATURE SUMMARY[/bold cyan]")
    console.print()

    for idx, fs in enumerate(report.feature_summaries, 1):
        tree = Tree(f"[bold magenta]{idx}. {fs.feature_name}[/bold magenta]")
        tree.add(f"[bold]What:[/bold]  {fs.what_it_does}")
        tree.add(f"[bold]How:[/bold]   {fs.how_implemented}")
        tree.add(f"[bold]Where:[/bold] {fs.where_used}")
        if fs.llm_explanation:
            tree.add(f"[bold]💡 AI Reasoning:[/bold] [italic]{fs.llm_explanation}[/italic]")
        tree.add(f"[bold]Files:[/bold] {fs.file_count} file(s)")
        console.print(tree)
        console.print()


# ── File classification summary ──────────────────────────────────────────────

def _render_file_classification(report: ScanReport) -> None:
    """Print a compact summary of file classification."""
    console.print("\n")
    console.rule("[bold cyan]📂 FILE CLASSIFICATION[/bold cyan]")
    console.print()

    bucket_counts: dict[FileBucket, int] = {}
    for cf in report.classified_files:
        bucket_counts[cf.bucket] = bucket_counts.get(cf.bucket, 0) + 1

    table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("Bucket", style="cyan")
    table.add_column("Count", style="yellow", justify="right")

    bucket_labels = {
        FileBucket.DEPENDENCY: "📦  Dependency files",
        FileBucket.SOURCE: "📄  Source files",
        FileBucket.CONFIG: "⚙️   Config files",
        FileBucket.IGNORED: "🚫  Ignored",
        FileBucket.SKIPPED: "⏭️   Skipped",
    }

    for bucket, label in bucket_labels.items():
        count = bucket_counts.get(bucket, 0)
        if count > 0:
            table.add_row(label, str(count))

    console.print(table)


# ── Audit summary panel ──────────────────────────────────────────────────────

def _render_summary(report: ScanReport) -> None:
    """Print the final audit summary in a clear, understandable panel."""
    if not report.summary:
        return

    console.print("\n")
    console.rule("[bold cyan]📝 AUDIT SUMMARY[/bold cyan]")
    console.print()

    # Determine border color based on verdict
    border_style = "green" if not report.verdict.ai_detected else "red"
    title = "[bold]Clean Repo Analysis[/bold]" if not report.verdict.ai_detected else "[bold]Detection Narrative[/bold]"

    summary_text = Text(report.summary, style="white")

    console.print(Panel(
        summary_text,
        title=title,
        border_style=border_style,
        padding=(1, 2),
        expand=True,
    ))


# ── GitHub clone helper ───────────────────────────────────────────────────────

def _clone_github_repo(url: str, branch: str) -> tuple[Path | None, Path | None]:
    """
    Clone a public GitHub repo to a temp directory.
    Returns (clone_path, tmp_dir) so the caller can clean up.
    """
    try:
        import git
    except ImportError:
        console.print(
            "[bold red]Error:[/bold red] GitPython not installed.\n"
            "  Fix: [cyan]pip install gitpython[/cyan]"
        )
        return None, None

    # Normalize URL
    url = url.rstrip("/")
    if url.endswith(".git"):
        url = url[:-4]

    if not url.startswith("https://"):
        console.print(
            "[bold red]Error:[/bold red] Only HTTPS GitHub URLs are supported.\n"
            "  Example: [cyan]https://github.com/user/repo[/cyan]"
        )
        return None, None

    repo_name = url.split("/")[-1]
    tmp_dir = Path(tempfile.mkdtemp(prefix="ai_detector_"))
    clone_dir = tmp_dir / "repo"

    console.print(
        f"\n[bold blue]⬇  Cloning[/bold blue] [cyan]{repo_name}[/cyan]  "
        f"[dim](branch: {branch}, shallow depth=1)[/dim]"
    )

    try:
        git.Repo.clone_from(url, str(clone_dir), branch=branch, depth=1)
        console.print(f"[bold green]✅ Clone complete![/bold green]\n")
        return clone_dir, tmp_dir

    except git.GitCommandError:
        # Branch might not exist — retry with default branch
        console.print(f"[yellow]⚠  Branch '{branch}' not found — retrying with default branch...[/yellow]")
        try:
            shutil.rmtree(clone_dir, ignore_errors=True)
            git.Repo.clone_from(url, str(clone_dir), depth=1)
            console.print(f"[bold green]✅ Clone complete![/bold green]\n")
            return clone_dir, tmp_dir
        except git.GitCommandError as e:
            console.print(f"[bold red]Clone failed:[/bold red] {e}")
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return None, None


# ── Main CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="ai-detector",
        description="🔍 AI Feature Detector — Scan codebases for AI/LLM usage",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py                                  ← interactive prompt (recommended)
  python cli.py /path/to/project
  python cli.py https://github.com/user/repo
  python cli.py /path/to/project --verbose
  python cli.py /path/to/project --json --output report.json
        """,
    )
    parser.add_argument(
        "path", nargs="?",
        help="Local directory path or GitHub URL (will prompt if omitted)",
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show file classification")
    parser.add_argument("--output", "-o", help="Save JSON report to file")
    parser.add_argument("--branch", "-b", default="main", help="GitHub branch (default: main)")

    args = parser.parse_args()
    raw_input = args.path

    # ── Interactive prompt when no argument is provided ───────────────────
    if not raw_input:
        console.print()
        console.print(Panel(
            "[bold white]🔍 AI Feature Detector[/bold white]  [dim]v1.0.0[/dim]\n\n"
            "Detect AI/LLM usage in any codebase — local or on GitHub.",
            border_style="blue",
            padding=(1, 3),
        ))
        console.print()
        console.print("[bold cyan]Choose scan target:[/bold cyan]\n")
        console.print("  [bold yellow][1][/bold yellow]  📁  Local directory path")
        console.print("  [bold yellow][2][/bold yellow]  🌐  GitHub repository URL")
        console.print()

        choice = console.input("[bold]Enter choice [1/2]: [/bold]").strip()

        if choice == "1":
            raw_input = console.input("\n[bold]📁 Enter local path:[/bold] ").strip()
        elif choice == "2":
            raw_input = console.input("\n[bold]🌐 Enter GitHub repo URL:[/bold] ").strip()
            branch_input = console.input("[bold]   Branch [default: main]:[/bold] ").strip()
            if branch_input:
                args.branch = branch_input
        else:
            console.print("\n[bold red]Invalid choice. Exiting.[/bold red]")
            sys.exit(1)

        if not raw_input:
            console.print("\n[bold red]No input provided. Exiting.[/bold red]")
            sys.exit(1)

    # ── Detect GitHub URL vs local path ──────────────────────────────────
    is_github = raw_input.startswith("https://github.com/") or raw_input.startswith("git@github.com:")
    tmp_dir = None
    target = None

    if is_github:
        target, tmp_dir = _clone_github_repo(raw_input, args.branch)
        if target is None:
            sys.exit(1)
    else:
        target = Path(raw_input).expanduser().resolve()
        if not target.exists():
            console.print(f"\n[bold red]Error:[/bold red] Path not found: [cyan]{raw_input}[/cyan]")
            sys.exit(1)
        if not target.is_dir():
            console.print(f"\n[bold red]Error:[/bold red] Not a directory: [cyan]{raw_input}[/cyan]")
            sys.exit(1)

    # ── Run the scan ──────────────────────────────────────────────────────
    try:
        scan_label = raw_input if is_github else str(target)

        if not args.json:
            console.print()
            console.print(Panel(
                f"[bold white]🔍 AI Feature Detector[/bold white]\n\n"
                f"Scanning: [cyan]{scan_label}[/cyan]",
                border_style="blue",
                padding=(1, 3),
            ))
            console.print()
            with console.status("[bold blue]Scanning codebase...[/bold blue]", spinner="dots"):
                report = run_scan(target)
        else:
            report = run_scan(target)

    finally:
        # Always clean up the cloned temp directory
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # ── Output ────────────────────────────────────────────────────────────
    if args.json or args.output:
        json_str = report.model_dump_json(indent=2)
        if args.output:
            Path(args.output).write_text(json_str, encoding="utf-8")
            if not args.json:
                console.print(f"[bold green]✅ Report saved to:[/bold green] {args.output}")
        if args.json:
            print(json_str)
        return

    # Rich terminal output
    _render_verdict(report)

    if report.verdict.ai_detected:
        _render_detections(report)
        _render_features(report)

    if args.verbose:
        _render_file_classification(report)

    _render_summary(report)

    console.print()
    console.rule("[dim]Scan complete[/dim]")
    console.print()


if __name__ == "__main__":
    main()
