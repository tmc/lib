#!/bin/bash
# Build a cubin corpus from every .cu in the lib tree with several
# toolkits and option sets, in parallel. Failures are skipped.
# Usage: corpus.sh LIBROOT OUT
# Then: CUBIN_CORPUS=OUT go test ./x/host/cubin
set -u
src=$1 out=$2
mkdir -p "$out"
cd "$src"
find nvidia examples -name '*.cu' -not -path '*/thirdparty/*' | sort > "$out/sources.txt"
while read -r f; do
	for spec in "12.9 sm_121a O3 -O3" "13.0 sm_121a O3 -O3" "13.5 sm_121a O3 -O3" \
		"13.0 sm_90a O3 -O3" "13.0 sm_80 O3 -O3" "13.0 sm_100a O3 -O3" \
		"13.0 sm_121a lineinfo -lineinfo" "13.0 sm_121a G -G" \
		"13.0 sm_121a rdc -rdc=true" "12.9 sm_121a rdc -rdc=true"; do
		echo "$spec|$f"
	done
done < "$out/sources.txt" > "$out/jobs.txt"
export out
job() {
	IFS='|' read -r spec f <<<"$1"
	set -- $spec
	local tk=$1 arch=$2 tag=$3; shift 3
	local base=$(echo "$f" | tr '/' '_' | sed 's/\.cu$//')
	local o="$out/$tk/$arch-$tag/$base.cubin"
	mkdir -p "$(dirname "$o")"
	timeout 180 /usr/local/cuda-$tk/bin/nvcc -arch=$arch -cubin "$@" -I"$(dirname "$f")" -o "$o" "$f" >/dev/null 2>&1 || rm -f "$o"
}
export -f job
tr '\n' '\0' < "$out/jobs.txt" | xargs -0 -P 12 -I{} bash -c 'job "$@"' _ {}
find "$out" -name '*.cubin' | wc -l
du -sh "$out"
