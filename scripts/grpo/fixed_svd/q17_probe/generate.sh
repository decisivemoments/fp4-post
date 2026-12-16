source "$(dirname "$0")/env.sh" "$@"
trap 'echo "$(date -Is) panel exit $?"' EXIT
idle
echo "$(date -Is) generating"
workers generate panel.py
sha256sum panel-?.json > panel.sha256
