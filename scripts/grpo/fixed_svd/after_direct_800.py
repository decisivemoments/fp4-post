"""On post3, retire only the specified Direct launcher after a stable save."""
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time


def log(*args):
    print(time.strftime("%FT%T%z"), *args, flush=True)


def checkpoint(path, step):
    zero = path / f"global_step{step}"
    state = path / "trainer_state.json"
    if json.loads(state.read_text())["global_step"] != step or (path / "latest").read_text().strip() != zero.name:
        return None
    files = [state, path/"model.safetensors", path/"scheduler.pt", zero/"mp_rank_00_model_states.pt",
             *(path/f"rng_state_{i}.pth" for i in range(8)),
             *(zero/f"bf16_zero_pp_rank_{i}_mp_rank_00_optim_states.pt" for i in range(8))]
    sizes = {str(f.relative_to(path)): f.stat().st_size for f in files}
    return sizes if all(sizes.values()) else None


def main(workspace, root, pid):
    root = Path(root).resolve()
    pid = int(pid)
    if not socket.gethostname().startswith("post3--") or not os.environ.get("TMUX"):
        raise RuntimeError("Expected post3 tmux")
    old = root.parent / "direct-qdq-g4-post3-20261214.B9XMOl"
    train = old / "batch-64/train"
    proc = Path(f"/proc/{pid}")
    start = (proc/"stat").read_text().split()[21]

    def identify():
        args = (proc/"cmdline").read_bytes().decode().split(chr(0))
        if (args[1:3] != ["-m", "accelerate.commands.launch"] or
                str(old/"code/src/grpo/grpo.py") not in args or
                Path(args[args.index("--output_dir")+1]).resolve() != train.resolve() or
                (proc/"stat").read_text().split()[21] != start):
            raise RuntimeError("Direct launcher changed")

    identify()
    baseline = checkpoint(train/"checkpoint-700", 700)
    if not baseline or (root/"batch-64").exists():
        raise RuntimeError("Check Direct 700 and new output directory")
    log("verified Direct pid", pid, "and checkpoint-700, waiting for 800")
    previous = None
    while True:
        identify()
        try:
            current = checkpoint(train/"checkpoint-800", 800)
        except (FileNotFoundError, json.JSONDecodeError):
            current = None
        if current and current == previous:
            break
        previous = current
        time.sleep(15)
    (root/"direct-800-sizes.json").write_text(json.dumps(current, indent=2))
    identify()
    log("stable checkpoint-800, SIGTERM to verified Direct launcher", pid)
    os.kill(pid, signal.SIGTERM)
    while proc.exists():
        time.sleep(3)
    log("launcher exited, starting aligned D preflight")
    os.execlp("bash", "bash", str(root/"code/scripts/grpo/run_ppu_qwen06_grpo.sh"),
              workspace, str(root), "fixed_all_w_svd_qdq", "post3", "high_batch")


if __name__ == "__main__":
    main(*sys.argv[1:])
