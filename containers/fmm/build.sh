#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
test -z "$(git status --porcelain)" || { echo 'Commit source before building'; exit 1; }
base=htp-ubuntu-base:22.04-45e9ddc6
expected=sha256:3b0904ac063a56dbfe1cd5496f5bc417ad9897e1e2e12768fa67be06fecf758a
test "$(docker image inspect "$base" --format '{{.Id}}')" = "$expected"
image=htp-fmm:19ef34e1-cpu-v1
out=artifacts/tools/fmm_19ef34e1_build1
test ! -e "$out" || { echo 'Preserve existing build attempt'; exit 1; }
if docker image inspect "$image" >/dev/null 2>&1; then echo 'Image already exists; inspect rather than overwrite'; exit 1; fi
mkdir -p "$out"
git rev-parse HEAD > "$out/git_revision.txt"
date -u +%Y-%m-%dT%H:%M:%SZ > "$out/started_utc.txt"
# Context contains the2.2MB public upstream source only, no workspace artifacts.
# No Python environment changes, GPU mounts, privileged containers or daemon changes.
set +e
DOCKER_BUILDKIT=0 docker build --pull=false --network=host \
    --cpu-period=100000 --cpu-quota=200000 --memory=4g \
    --build-arg HTTP_PROXY= --build-arg HTTPS_PROXY= --build-arg http_proxy= --build-arg https_proxy= \
    --iidfile "$out/image.id" -t "$image" -f containers/fmm/Dockerfile third_party/fmm \
    > "$out/build.log" 2>&1
code=$?
set -e
printf '%s\n' "$code" > "$out/exit_code.txt"
date -u +%Y-%m-%dT%H:%M:%SZ > "$out/ended_utc.txt"
if [ "$code" -ne 0 ]; then tail -60 "$out/build.log"; exit "$code"; fi
docker image inspect "$image" > "$out/image_inspect.json"
docker run --rm --network=none --cpus=2 --memory=4g "$image" \
    cat /opt/fmm-install/binary_sha256.txt > "$out/binary_sha256.txt"
docker run --rm --network=none --cpus=2 --memory=4g "$image" \
    cat /opt/fmm-install/dependency_versions.tsv > "$out/dependency_versions.tsv"
cat "$out/image.id"
