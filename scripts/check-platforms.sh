#!/bin/sh
# Build every tracked module for the platforms claimed in scripts/modules.txt.
set -eu

list=scripts/modules.txt
[ -f "$list" ] || { echo "error: $list is missing" >&2; exit 1; }

work=$(mktemp -d "${TMPDIR:-/tmp}/lib-platform-check.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM

sed -e 's/#.*//' -e '/^[[:space:]]*$/d' "$list" >"$work/rows"
[ -s "$work/rows" ] || { echo "error: $list has no modules" >&2; exit 1; }

awk '{print $1}' "$work/rows" | sort >"$work/listed"
git ls-files '*go.mod' | while IFS= read -r f; do dirname "$f"; done | sort >"$work/tracked"
if ! cmp -s "$work/listed" "$work/tracked"; then
	echo "error: $list does not match tracked go.mod files" >&2
	comm -23 "$work/listed" "$work/tracked" | sed 's/^/  orphan row in modules.txt: /' >&2
	comm -13 "$work/listed" "$work/tracked" | sed 's/^/  missing row in modules.txt: /' >&2
	exit 1
fi

: >"$work/failures"
checked=0
while IFS= read -r row; do
	dir=$(printf '%s\n' "$row" | awk '{print $1}')
	platforms=$(printf '%s\n' "$row" | awk '{print $4}' | tr ',' ' ')
	if [ -z "$platforms" ]; then
		echo "error: $dir has no platforms listed in $list" >&2
		echo "$dir (no platforms)" >>"$work/failures"
		continue
	fi
	gowork=$(bash scripts/gowork.sh --quiet --out "$work/go.work" "$dir" 2>/dev/null || echo "off")
	for target in $platforms; do
		os=${target%/*}
		arch=${target#*/}
		checked=$((checked + 1))
		if (cd -P "$dir" && GOWORK="$gowork" GOOS="$os" GOARCH="$arch" go build -o /dev/null ./...) >"$work/build.log" 2>&1; then
			echo "ok   $dir $target"
		else
			echo "FAIL $dir $target"
			sed 's/^/     /' "$work/build.log"
			echo "$dir $target" >>"$work/failures"
		fi
	done
done <"$work/rows"

if [ "$checked" -eq 0 ]; then
	echo "error: 0 platform builds executed" >&2
	exit 1
fi
if [ -s "$work/failures" ]; then
	echo "error: claimed targets that do not build:" >&2
	sed 's/^/  /' "$work/failures" >&2
	exit 1
fi
echo "Every module builds for every platform it claims ($checked builds)."
