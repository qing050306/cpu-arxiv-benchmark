"""Portable command-line entry point; heavy imports follow thread configuration."""
import argparse
from pathlib import Path
import sys
from .config import load_config, smoke_config, trials_for
from .io import read_json, write_json
from .runtime import configure_environment


def parser():
    p = argparse.ArgumentParser(prog="cpu-arxiv", description="CPU experiments on the course ogbn-arxiv split")
    p.add_argument("--version", action="version", version="cpu-arxiv-benchmark 1.0.0")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "demo"):
        q = sub.add_parser(name, help="Run the experiment" if name == "run" else "Run a small synthetic integration example")
        q.add_argument("--config", type=Path, default=Path("configs/course.json"))
        q.add_argument("--output-dir", type=Path, required=True)
        q.add_argument("--resume", action="store_true")
        if name == "run":
            q.add_argument("--data-dir", type=Path, required=True, help="Directory containing raw/*.csv.gz")
            q.add_argument("--profile", choices=("full", "baselines", "tuning", "final"), default="full")
    q = sub.add_parser("plan", help="List configured trials without training")
    q.add_argument("--config", type=Path, default=Path("configs/course.json"))
    q.add_argument("--profile", choices=("full", "baselines", "tuning", "final"), default="full")
    q = sub.add_parser("doctor", help="Check package versions and native CPU thread control")
    q.add_argument("--config", type=Path, default=Path("configs/course.json"))
    q.add_argument("--threads", type=int, choices=(1, 2, 4), default=1)
    q = sub.add_parser("download", help="Obtain and verify the six official raw files")
    q.add_argument("--config", type=Path, default=Path("configs/course.json"))
    q.add_argument("--data-dir", type=Path, default=Path("data/arxiv"))
    q.add_argument("--archive", type=Path, help="Use an already downloaded arxiv.zip")
    q = sub.add_parser("summarize", help="Regenerate tables and figures from completed trials")
    q.add_argument("--run-dir", type=Path, required=True)
    q = sub.add_parser("verify", help="Recompute metrics and check result integrity")
    q.add_argument("--run-dir", type=Path, required=True)
    q.add_argument("--reference", type=Path, help="Optional results/reference/metrics.json")
    q = sub.add_parser("_worker", help=argparse.SUPPRESS)
    q.add_argument("--run-dir", type=Path, required=True)
    q.add_argument("--trial-id", required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "_worker":
        spec = read_json(args.run_dir / "trials" / args.trial_id / "trial_spec.json")
        configure_environment(spec["blas_threads"], spec["openmp_threads"])
        from .worker import run_trial
        run_trial(args.run_dir, args.trial_id)
        return 0
    configure_environment(getattr(args, "threads", 1), getattr(args, "threads", 1))
    if args.command in {"run", "demo"}:
        from .runner import run
        config = load_config(args.config)
        if args.command == "demo":
            from .data import make_demo
            config = smoke_config(config)
            synthetic = args.output_dir.resolve().with_name(args.output_dir.name + "_synthetic_input")
            if not args.resume:
                make_demo(synthetic, config)
            run(config, synthetic, args.output_dir, profile="smoke", resume=args.resume)
        else:
            run(config, args.data_dir, args.output_dir, profile=args.profile, resume=args.resume)
    elif args.command == "plan":
        plan = trials_for(load_config(args.config), args.profile)
        for spec in plan:
            print(f"{spec['id']:24s} {spec['phase']:10s} {spec['family']:15s} {spec['variant']}")
        print(f"Trials: {len(plan)}; supervised fits: {sum(s['task'] != 'graph' for s in plan)}")
    elif args.command == "doctor":
        from .runtime import check_versions, native_thread_status
        print(check_versions(load_config(args.config)["versions"]))
        print(native_thread_status(args.threads, args.threads))
    elif args.command == "download":
        from .download import download
        print(download(args.data_dir, load_config(args.config), args.archive))
    elif args.command == "summarize":
        from .summary import summarize
        print(summarize(args.run_dir))
    elif args.command == "verify":
        from .verify import verify
        result = verify(args.run_dir, args.reference)
        print(f"Verification: {result['checks_passed']}/{result['checks_total']} checks passed")
        for check in result["checks"]:
            if not check["passed"]:
                print("FAIL:", check["check"], check.get("detail"))
        return 0 if result["passed"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
