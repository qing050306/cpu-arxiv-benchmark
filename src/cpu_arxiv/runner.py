"""Sequential execution, resumable outputs and per-trial process isolation."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import os
import subprocess
import sys
import time
from .config import trials_for
from .io import read_json, write_json, code_hash, object_hash, verify_artifacts


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def run_lock(path):
    """OS releases the lock even if an interrupted process exits unexpectedly."""
    with Path(path).open("a+b") as handle:
        handle.seek(0)
        if not handle.read(1):
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another process is using this run directory.") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def launch_trial(output, spec):
    trial_dir = output / "trials" / spec["id"]
    trial_dir.mkdir(parents=True, exist_ok=True)
    write_json(trial_dir / "trial_spec.json", spec)
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(spec["blas_threads"])
    env["OMP_NUM_THREADS"] = str(spec["openmp_threads"])
    command = [sys.executable, "-X", "utf8", "-m", "cpu_arxiv", "_worker", "--run-dir", str(output), "--trial-id", spec["id"]]
    started = time.perf_counter()
    with (trial_dir / "stdout.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            next_notice = 15.0
            while process.poll() is None:
                time.sleep(0.5)
                elapsed = time.perf_counter() - started
                if elapsed >= next_notice:
                    print(f"  {spec['id']}: running for {elapsed:.0f}s", flush=True)
                    next_notice += 15.0
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if process.returncode:
        tail = "\n".join((trial_dir / "stdout.log").read_text(encoding="utf-8", errors="replace").splitlines()[-25:])
        write_json(trial_dir / "failure.json", {"exit_code": process.returncode, "time": utc_now()})
        raise RuntimeError(f"Trial {spec['id']} failed (exit {process.returncode}).\n{tail}")
    record = read_json(trial_dir / "result.json")
    if record.get("status") != "complete" or record.get("spec_sha256") != object_hash(spec) or not verify_artifacts(trial_dir, record):
        raise RuntimeError("Incomplete or inconsistent trial artifacts: " + spec["id"])
    return record


def run(config, data_dir, output_dir, profile="full", resume=False):
    from .data import prepare, check_raw
    from .runtime import check_versions
    from .summary import summarize
    output = Path(output_dir).resolve()
    data_dir = Path(data_dir).resolve()
    plan = trials_for(config, profile)
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    elif not output.is_dir():
        raise FileNotFoundError("Resume requires an existing output directory.")
    with run_lock(output / ".run.lock"):
        return _run_locked(config, data_dir, output, profile, resume, plan, prepare, check_raw, check_versions, summarize)


def _run_locked(config, data_dir, output, profile, resume, plan, prepare, check_raw, check_versions, summarize):
    identity = {"config_sha256": object_hash(config), "code_sha256": code_hash(), "plan_sha256": object_hash(plan), "profile": profile}
    if resume:
        manifest = read_json(output / "manifest.json")
        if any(manifest.get(k) != v for k, v in identity.items()):
            raise ValueError("Resume requires unchanged code, configuration and profile. Use a new output directory.")
        if read_json(output / "config.json") != config or read_json(output / "run_plan.json") != plan:
            raise ValueError("Saved configuration or plan was modified.")
    else:
        manifest = {"schema_version": 1, "created_utc": utc_now(), "status": "running", **identity,
                    "environment": check_versions(config["versions"]), "planned_trials": len(plan),
                    "planned_supervised_fits": sum(t["task"] != "graph" for t in plan),
                    "data_source": str(data_dir), "sessions": []}
        write_json(output / "config.json", config)
        write_json(output / "run_plan.json", plan)
        write_json(output / "manifest.json", manifest)
    session = {"started_utc": utc_now(), "resume": resume, "executed_trials": 0, "skipped_trials": 0}
    manifest["sessions"].append(session)
    manifest["status"] = "running"
    write_json(output / "manifest.json", manifest)
    started = time.perf_counter()
    try:
        prepared_file = output / "prepared/summary.json"
        if prepared_file.exists():
            preparation = read_json(prepared_file)
            if not verify_artifacts(output / "prepared", preparation) or check_raw(data_dir, config) != preparation["raw_sha256"]:
                raise RuntimeError("Prepared inputs or raw data changed. Start a fresh run.")
        else:
            if (output / "prepared").exists():
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                (output / "prepared").rename(output / ("prepared_incomplete_" + stamp))
            print("Preparing inputs from raw CSV files...", flush=True)
            preparation = prepare(data_dir, output, config)
        manifest["split_sha256"] = preparation["split_sha256"]
        write_json(output / "manifest.json", manifest)
        for i, spec in enumerate(plan, 1):
            trial_dir = output / "trials" / spec["id"]
            result_path = trial_dir / "result.json"
            if result_path.exists():
                record = read_json(result_path)
                if record.get("status") != "complete" or record.get("spec_sha256") != object_hash(spec) or not verify_artifacts(trial_dir, record):
                    raise RuntimeError("Completed trial was modified: " + spec["id"])
                session["skipped_trials"] += 1
                print(f"[{i:03d}/{len(plan):03d}] verified, skip {spec['id']}", flush=True)
                continue
            print(f"[{i:03d}/{len(plan):03d}] {spec['stage_name']} / {spec['variant']}", flush=True)
            record = launch_trial(output, spec)
            session["executed_trials"] += 1
            detail = f"Acc={record['accuracy']:.6f}, Macro-F1={record['macro_f1']:.6f}" if spec["task"] == "classification" else (
                f"R2={record['r2']:.6f}, MAE={record['mae']:.6f}" if spec["task"] == "regression" else f"Q={record['modularity']:.6f}")
            print(f"  done: {detail}; fit={record['fit_seconds']:.3f}s", flush=True)
            write_json(output / "manifest.json", manifest)
        summarize(output, make_plots=True)
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        manifest["last_error"] = str(exc)
        raise
    finally:
        session["finished_utc"] = utc_now()
        session["wall_seconds"] = time.perf_counter() - started
        write_json(output / "manifest.json", manifest)
    print(f"Completed {len(plan)} trials. Tables and figures: {output / 'summary'}", flush=True)
    return manifest
