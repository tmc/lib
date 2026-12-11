#!/bin/bash
# gowork.sh builds a hermetic go.work containing only the requested module(s)
# plus the sibling github.com/tmc/lib/* modules they transitively require.
#
# Shared by all.bash and nvidia/internal/cmd/hostgate.
#
# Usage:
#   scripts/gowork.sh [--root DIR] [--out FILE] [--quiet] [--all | <module>...]
#
# Prints the written go.work path to stdout. Reports which modules were used
# and which were dropped (e.g. missing local replace target) to stderr unless
# --quiet is passed.
set -euo pipefail

root=""
out=""
all_mods=0
quiet=0
targets=()

while [ $# -gt 0 ]; do
	case "$1" in
	--root)
		root=$2
		shift 2
		;;
	--out)
		out=$2
		shift 2
		;;
	--all)
		all_mods=1
		shift
		;;
	--quiet)
		quiet=1
		shift
		;;
	-*)
		echo "gowork.sh: unknown flag: $1" >&2
		exit 2
		;;
	*)
		targets+=("${1%/}")
		shift
		;;
	esac
done

if [ -z "$root" ]; then
	root=$(cd "$(dirname "$0")/.." && pwd -P)
else
	root=$(cd "$root" && pwd -P)
fi

if [ "$all_mods" -eq 0 ] && [ ${#targets[@]} -eq 0 ]; then
	echo "gowork.sh: specify --all or one or more module directories" >&2
	exit 2
fi

missing_replace_target() {
	local dir=$1 target
	awk -F'=>' '$1 !~ /^[[:space:]]*\/\// && NF > 1 { split($2, f, " "); if (f[1] ~ /^\./) print f[1] }' "$dir/go.mod" |
		while IFS= read -r target; do
			if [ ! -d "$dir/$target" ]; then
				echo "$target"
				break
			fi
		done
}

repo_requires() {
	local dir=$1
	awk '
		/^[[:space:]]*\/\// { next }
		$1 == "require" && $2 == "(" { in_req = 1; next }
		in_req && $1 == ")" { in_req = 0; next }
		in_req && $1 ~ /^github\.com\/tmc\/lib\// {
			m = $1; sub(/^github\.com\/tmc\/lib\//, "", m); print m; next
		}
		$1 == "require" && $2 ~ /^github\.com\/tmc\/lib\// {
			m = $2; sub(/^github\.com\/tmc\/lib\//, "", m); print m; next
		}
	' "$dir/go.mod" | sort -u
}

# Discover known repo modules from scripts/modules.txt (fallback: git ls-files).
known_modules=()
if [ -f "$root/scripts/modules.txt" ]; then
	while IFS= read -r m; do
		[ -n "$m" ] && known_modules+=("$m")
	done < <(sed -e 's/#.*//' -e '/^[[:space:]]*$/d' "$root/scripts/modules.txt" | awk '{print $1}' | sort -u)
else
	while IFS= read -r m; do
		[ -n "$m" ] && known_modules+=("$m")
	done < <(git -C "$root" ls-files '*go.mod' | xargs -n1 dirname | sort -u)
fi

queue=()
if [ "$all_mods" -eq 1 ]; then
	queue=("${known_modules[@]}")
else
	queue=("${targets[@]}")
fi

# BFS transitive closure over github.com/tmc/lib/* requires.
seen_list=""
used=()
dropped=()

is_seen() {
	case " $seen_list " in
	*" $1 "*) return 0 ;;
	*) return 1 ;;
	esac
}

i=0
while [ $i -lt ${#queue[@]} ]; do
	m=${queue[$i]}
	i=$((i + 1))
	is_seen "$m" && continue
	seen_list="$seen_list $m"

	moddir="$root/$m"
	if [ ! -f "$moddir/go.mod" ]; then
		dropped+=("$m (missing go.mod)")
		continue
	fi
	missing=$(missing_replace_target "$moddir")
	if [ -n "$missing" ]; then
		dropped+=("$m (missing replace target $missing)")
		continue
	fi
	used+=("$m")
	while IFS= read -r dep; do
		[ -z "$dep" ] && continue
		if [ -f "$root/$dep/go.mod" ] && ! is_seen "$dep"; then
			queue+=("$dep")
		fi
	done < <(repo_requires "$moddir")
done

if [ ${#used[@]} -eq 0 ]; then
	echo "gowork.sh: no usable modules found" >&2
	exit 1
fi

sorted_used=()
while IFS= read -r m; do
	[ -n "$m" ] && sorted_used+=("$m")
done < <(printf '%s\n' "${used[@]}" | sort -u)

if [ -z "$out" ]; then
	tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/lib-gowork.XXXXXX")
	out="$tmpdir/go.work"
fi

{
	echo "go 1.27.0"
	echo
	echo "use ("
	for m in "${sorted_used[@]}"; do
		printf '\t"%s/%s"\n' "$root" "$m"
	done
	echo ")"
} >"$out"

if [ "$quiet" -eq 0 ]; then
	echo "gowork: used (${#sorted_used[@]}): ${sorted_used[*]}" >&2
	if [ ${#dropped[@]} -gt 0 ]; then
		for d in "${dropped[@]}"; do
			echo "gowork: dropped $d" >&2
		done
	fi
fi

echo "$out"
