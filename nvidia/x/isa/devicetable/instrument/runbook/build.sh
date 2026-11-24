#!/bin/sh
# build.sh builds the bundle measure-node.sh runs: the instruments for
# GOOS/GOARCH (default linux/arm64, a Grace node) and the script, in DIR.
# Run it from a clean checkout of the commit to measure with; it needs Go
# and no GPU.
#
# Usage: build.sh DIR
#
# With BUILD_PRINT_ROOT set, build.sh prints the module root it resolved
# and exits.

set -eu

here=$(cd "$(dirname "$0")" && pwd)

# root is the nearest directory above this script whose go.mod declares
# the nvidia module, however deep the script sits in the tree.
root=$here
until grep -qx 'module github.com/tmc/lib/nvidia' "$root/go.mod" 2>/dev/null; do
	if [ "$root" = / ]; then
		echo "build.sh: no go.mod for module github.com/tmc/lib/nvidia above $here" >&2
		exit 2
	fi
	root=$(dirname "$root")
done
if [ -n "${BUILD_PRINT_ROOT:-}" ]; then
	echo "$root"
	exit 0
fi

dir=${1:?usage: build.sh DIR}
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
cp "$here/measure-node.sh" "$here/numa.sh" "$here/README.md" "$dir/"
echo "build.sh: $dir for $GOOS/$GOARCH at $commit"
