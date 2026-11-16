#!/bin/sh
# build.sh builds the bundle measure-node.sh runs: the instruments for
# GOOS/GOARCH (default linux/arm64, a Grace node) and the script, in DIR.
# Run it from a clean checkout of the commit to measure with; it needs Go
# and no GPU.
#
# Usage: build.sh DIR

set -eu

dir=${1:?usage: build.sh DIR}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd) # the nvidia module
if [ -e "$dir" ]; then
	echo "build.sh: $dir exists; give a new directory" >&2
	exit 2
fi
mkdir -p "$dir/bin"
dir=$(cd "$dir" && pwd)

cd "$root"
commit=$(git rev-parse --short=12 HEAD)
if [ -n "$(git status --porcelain -- .)" ]; then
	commit="$commit+dirty"
fi
export GOOS="${GOOS:-linux}" GOARCH="${GOARCH:-arm64}" CGO_ENABLED=0
go build -C x/cmd -o "$dir/bin/cudabin" ./cudabin
go build -C x/cmd -o "$dir/bin/nvtelemetry" ./nvtelemetry
go build -C x/cmd -o "$dir/bin/hostmembw" ./hostmembw
go test -c -o "$dir/bin/gemmrate.test" ./x/obs/diag/gemmrate
go test -c -o "$dir/bin/icacheprobe.test" ./x/obs/diag/icacheprobe
go test -c -o "$dir/bin/launchprobe.test" ./x/obs/diag/launchprobe
go test -c -o "$dir/bin/peerprobe.test" ./x/obs/diag/peerprobe
echo "$commit" >"$dir/bin/COMMIT"
cp "$here/measure-node.sh" "$here/README.md" "$dir/"
echo "build.sh: $dir for $GOOS/$GOARCH at $commit"
