#!/bin/bash
# all.bash vets every tracked Go module standalone, with GOWORK=off.
#
# Usage: ./all.bash [moduledir...]
#
# A module whose go.mod has a local replace target that does not exist
# is reported as SKIP, not PASS. The summary counts always sum to the
# number of modules checked.

set -u

# missing_replace_target prints the first local replace target of the
# module in directory $1 that does not exist, or nothing.
missing_replace_target() {
	local dir=$1 target
	# Only replace directives use "=>"; local targets start with ".".
	awk -F'=>' '$1 !~ /^[[:space:]]*\/\// && NF > 1 { split($2, f, " "); if (f[1] ~ /^\./) print f[1] }' "$dir/go.mod" |
		while read -r target; do
			if [ ! -d "$dir/$target" ]; then
				echo "$target"
				break
			fi
		done
}

main() {
	cd "$(dirname "$0")" || exit 2
	local all mods m pass=0 fail=0 skip=0 n=0 t0 out target
	all=$(git ls-files '*go.mod' | xargs -n1 dirname | sort)
	if [ $# -gt 0 ]; then
		for m in "$@"; do
			m=${m%/}
			if ! echo "$all" | grep -qx -- "$m"; then
				echo "all.bash: not a module: $m"
				exit 2
			fi
		done
		mods="$*"
	else
		mods=$all
	fi
	for m in $mods; do
		m=${m%/}
		n=$((n + 1))
		target=$(missing_replace_target "$m")
		if [ -n "$target" ]; then
			echo "SKIP  $m  (missing replace target $target)"
			skip=$((skip + 1))
			continue
		fi
		t0=$(date +%s)
		if out=$(cd "$m" && GOWORK=off go vet ./... 2>&1); then
			echo "PASS  $m  $(($(date +%s) - t0))s"
			pass=$((pass + 1))
		else
			echo "FAIL  $m"
			echo "$out" | head -20 | sed 's/^/    /'
			fail=$((fail + 1))
		fi
	done
	echo "all.bash: $pass passed, $fail failed, $skip skipped, $n modules"
	[ "$fail" -eq 0 ] && [ "$n" -gt 0 ]
}

[ "${BASH_SOURCE[0]}" = "$0" ] && main "$@"
