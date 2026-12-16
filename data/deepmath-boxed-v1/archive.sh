#!/usr/bin/env bash
# Publish once from the verified PPU build. Keep the active Git index untouched.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
cd "$repo"
ref=refs/heads/codex/deepmath-boxed-v1
src=outputs/grpo/ppu-deepmath-boxed-1216
[[ $(git branch --show-current) == codex/fp4-thesis-diagnostics && -z $(git status --porcelain) ]]
git ls-remote --exit-code origin "$ref" && exit 1 || [[ $? == 2 ]]
(cd "$src"; sha256sum -c validated.sha256)
files=(train-data/train.parquet train-data/manifest.json preflight/calibration.json quarantine.json old-to-new.json calibration-map.json)
export GIT_INDEX_FILE="$(mktemp -d)/index"
git read-tree --empty
for file in "${files[@]}"; do
    blob=$(git hash-object -w "$src/$file")
    git update-index --add --cacheinfo 100644 "$blob" "$file"
done
notice=$(git rev-parse HEAD:data/deepmath-boxed-v1/NOTICE.md)
git update-index --add --cacheinfo 100644 "$notice" NOTICE.md
commit=$(git -c user.name=Codex -c user.email=codex@localhost commit-tree "$(git write-tree)" -m 'DeepMath boxed v1, 100435 rows, build 44ee783 and calibration 59034a5')
echo "$commit"
git ls-tree -r "$commit"
git push origin "$commit:$ref"
[[ $(git ls-remote origin "$ref" | cut -f1) == "$commit" ]]
echo "VERIFIED $commit"
