"""CLI for the local, offline reference workflow."""

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

from autodj import BeatloomError


def _library(args: argparse.Namespace) -> tuple[dict, int]:
    from autodj.library import analyze_sources, default_database, discover, library, scan_track

    sources = discover(args.paths)
    database = (args.db or default_database()).resolve()
    if args.command == "analyze":
        reports, errors = analyze_sources(sources, database)
        return {"database": str(database), "tracks": reports, "errors": errors}, int(bool(errors))
    reports, errors = [], []
    with library(database, sources=tuple(sources)) as db:
        for path in sources:
            try:
                reports.append(scan_track(db, path))
            except (BeatloomError, OSError) as exc:
                errors.append({"path": str(path), "error": str(exc)})
    return {"database": str(database), "tracks": reports, "errors": errors}, int(bool(errors))


def _render(args: argparse.Namespace) -> tuple[dict, int]:
    from autodj.plans import load_session
    from autodj.render import render_session

    return render_session(load_session(args.plan), args.output_dir,
                          preview=getattr(args, "transition", None)), 0


def _seconds(value: str) -> float:
    duration = re.fullmatch(r"(\d+(?:\.\d+)?)([sm])", value)
    if not duration:
        raise argparse.ArgumentTypeError("use a duration such as 90s or 30m")
    return float(duration[1]) * (60 if duration[2] == "m" else 1)


def _plan(args: argparse.Namespace) -> tuple[dict, int]:
    from autodj.library import default_database
    from autodj.planner import create_plan, publish_plan

    if args.output_dir and (args.output_dir.exists() or args.output_dir.is_symlink()):
        raise BeatloomError(f"Output directory already exists: {args.output_dir}")
    manifest, decision = create_plan(
        args.paths, args.db or default_database(), args.duration, seed=args.seed,
        master_bpm=args.master_bpm, excludes=args.exclude, min_tracks=args.min_tracks,
    )
    if args.dry_run:
        return {"session": manifest, "decisions": decision}, 0
    return publish_plan(args.output_dir, manifest, decision), 0


def _demo(args: argparse.Namespace) -> tuple[dict, int]:
    from autodj.demo import demo

    return demo(args.output_dir, args.minutes), 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autodj", description="Beatloom offline reference mixer")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (("scan", "Inventory local audio"), ("analyze", "Analyze local audio")):
        command = commands.add_parser(name, help=description)
        command.add_argument("paths", nargs="+", type=Path, help="Audio files or library directories")
        command.add_argument("--db", type=Path, help="Override the per-user SQLite database")
        command.set_defaults(handler=_library)
    plan = commands.add_parser("plan", help="Choose tracks and transitions for an offline set")
    plan.add_argument("paths", nargs="+", type=Path, help="Local audio files or library directories")
    plan.add_argument("--duration", required=True, type=_seconds, help="Target duration, e.g. 30m")
    plan.add_argument("--db", type=Path, help="Override the per-user SQLite database")
    plan.add_argument("--seed", type=int, default=0, help="Deterministic tie-breaking seed")
    plan.add_argument("--master-bpm", type=float, help="Override the automatically chosen master BPM")
    plan.add_argument("--min-tracks", type=int, default=1, help="Minimum number of distinct tracks")
    plan.add_argument("--exclude", type=Path, action="append",
                      help="Exclude a local file or directory and byte-identical copies (repeatable)")
    plan_mode = plan.add_mutually_exclusive_group(required=True)
    plan_mode.add_argument("--output-dir", type=Path, help="New directory for the plan and decisions")
    plan_mode.add_argument("--dry-run", action="store_true", help="Print plan without creating a bundle")
    plan.set_defaults(handler=_plan)
    render = commands.add_parser("render", help="Render a session of explicitly ordered tracks")
    render.add_argument("--plan", required=True, type=Path, help="Ordered session manifest JSON")
    mode = render.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path, help="New directory for WAV, cues and metrics")
    mode.add_argument("--dry-run", action="store_true", help="Validate and print the frame schedule")
    render.set_defaults(handler=_render)
    preview = commands.add_parser("preview", help="Render only one transition overlap from a plan")
    preview.add_argument("--plan", required=True, type=Path, help="Ordered session manifest JSON")
    preview.add_argument("--transition", type=int, default=1, help="Transition number (1-based)")
    preview.add_argument("--output-dir", required=True, type=Path, help="New directory for preview")
    preview.set_defaults(handler=_render)
    demo = commands.add_parser("demo", help="Generate, analyze and render a synthetic reference set")
    demo.add_argument("--minutes", type=int, default=30, help="Reference duration (2–60, default 30)")
    demo.add_argument("--output-dir", required=True, type=Path, help="New directory for the demo")
    demo.set_defaults(handler=_demo)
    args = parser.parse_args(argv)
    try:
        result, status = args.handler(args)
        print(json.dumps(result, indent=2, allow_nan=False))
        return status
    except (BeatloomError, OSError, sqlite3.Error) as exc:
        print(f"autodj: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("autodj: canceled", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
