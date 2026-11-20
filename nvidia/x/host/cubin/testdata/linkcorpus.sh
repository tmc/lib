#!/bin/bash
# linkcorpus.sh makes a corpus for TestLinkCorpus: for each relocatable
# object in SRC (as testdata/corpus.sh builds with -rdc), a directory in
# OUT holding the object and nvJitLink's output for it alone, and for
# each directory of objects given after SRC, one link of all of them.
#
# Usage: linkcorpus.sh ARCH SRC OUT [OBJDIR...]
# then:  CUBIN_LINK_CORPUS=OUT go test -run TestLinkCorpus
set -e
arch=$1 src=$2 out=$3
shift 3
cd "$(dirname "$0")/.."
go build -o "$out/nvjitlink.bin" ./testdata/nvjitlink
link() {
	local d=$1
	shift
	mkdir -p "$d"
	cp "$@" "$d/"
	"$out/nvjitlink.bin" -arch "$arch" -o "$d/nvjitlink.cubin" "$d"/*.o 2>"$d/log" || rm -rf "$d"
}
for f in "$src"/*.cubin; do
	n=$(basename "$f" .cubin)
	cp "$f" "$out/$n.o"
	link "$out/$n" "$out/$n.o"
	rm "$out/$n.o"
done
for d in "$@"; do
	link "$out/multi-$(basename "$d")" "$d"/*.o
done
rm "$out/nvjitlink.bin"
