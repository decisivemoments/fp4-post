#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
repo=$PWD
branch=codex/fp4-thesis-diagnostics
archive=outputs/archive/paper-logs-2026-12-12
published=docs/results/2026-12-12-night/pro6000
mkdir -p "$archive"
exec 9>"$archive/pro6000-finalize.lock"
flock -n 9

export GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=8"
cp tools/archive_paper_logs.py "$archive/pro6000-final-exporter.py"
git rev-parse HEAD > "$archive/pro6000-final-exporter-commit.txt"
printf '%s waiting for the two overnight training queues\n' "$(date -Is)"
while tmux has-session -t =native-moving-panel-qwen 2>/dev/null ||
      tmux has-session -t =native-moving-panel-math 2>/dev/null; do
    sleep 30
done

capture=$(mktemp -d "$archive/pro6000-final.XXXXXXXX")
/usr/bin/python3 "$archive/pro6000-final-exporter.py" --output "$capture/pro6000" \
    --host pro6000 --status final nvfp4-mean-svd-2026-12-12 \
    native-small-fast-2026-12-12 native-moving-panel-2026-12-12
printf '%s final capture is %s\n' "$(date -Is)" "$capture"

checkout=$(mktemp -d /tmp/fp4-paper-log-publish.XXXXXXXX)
git clone --single-branch --branch "$branch" "$(git remote get-url origin)" "$checkout"
mkdir -p "$checkout/$published"
cp -a "$repo/$capture/pro6000/." "$checkout/$published/"
git -C "$checkout" add -- "$published"
git -C "$checkout" -c user.name="FP4 Experiment Archive" \
    -c user.email="fp4-archive@users.noreply.github.com" \
    commit -m "Archive final Pro 6000 overnight GRPO logs"
for attempt in 1 2 3; do
    if git -C "$checkout" push origin "HEAD:refs/heads/$branch"; then
        git -C "$checkout" rev-parse HEAD > "$archive/pro6000-published-commit.txt"
        printf '%s published %s\n' "$(date -Is)" "$(cat "$archive/pro6000-published-commit.txt")"
        exit 0
    fi
    if (( attempt < 3 )); then
        sleep 15
        git -C "$checkout" -c user.name="FP4 Experiment Archive" \
            -c user.email="fp4-archive@users.noreply.github.com" \
            pull --rebase origin "$branch"
    fi
done
printf 'GitHub publication failed. Capture retained at %s\n' "$capture" >&2
exit 1
