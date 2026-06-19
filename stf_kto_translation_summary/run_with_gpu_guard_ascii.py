import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def query_gpu_memory_mib():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        return None
    values = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            values.append(int(float(line)))
        except ValueError:
            continue
    return max(values) if values else None


def terminate_process(proc):
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-gpu-memory-mib", type=int, default=15000)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--max-violations", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=float, default=0.0)
    parser.add_argument("--stdout-log", required=True)
    parser.add_argument("--stderr-log", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--cwd", default="")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("No command provided after --")

    stdout_log = Path(args.stdout_log)
    stderr_log = Path(args.stderr_log)
    stdout_log.parent.mkdir(parents=True, exist_ok=True)
    stderr_log.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    peak_mib = 0
    violations = 0
    stopped_by_guard = False

    with open(stdout_log, "w", encoding="utf-8", errors="replace") as out_f, open(
        stderr_log, "w", encoding="utf-8", errors="replace"
    ) as err_f:
        proc = subprocess.Popen(
            command,
            cwd=args.cwd or None,
            stdout=out_f,
            stderr=err_f,
            text=True,
        )
        while proc.poll() is None:
            used_mib = query_gpu_memory_mib()
            if used_mib is not None:
                peak_mib = max(peak_mib, used_mib)
                if used_mib > args.max_gpu_memory_mib:
                    violations += 1
                else:
                    violations = 0
                if violations >= args.max_violations:
                    stopped_by_guard = True
                    terminate_process(proc)
                    break

            if args.timeout_seconds and time.time() - start > args.timeout_seconds:
                stopped_by_guard = True
                terminate_process(proc)
                break

            time.sleep(args.poll_seconds)

        exit_code = proc.poll()

    summary = {
        "command": command,
        "exit_code": exit_code,
        "elapsed_seconds": round(time.time() - start, 2),
        "peak_gpu_memory_mib": peak_mib,
        "max_gpu_memory_mib": args.max_gpu_memory_mib,
        "stopped_by_guard": stopped_by_guard,
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
    }
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if stopped_by_guard:
        sys.exit(100)
    sys.exit(exit_code or 0)


if __name__ == "__main__":
    main()

