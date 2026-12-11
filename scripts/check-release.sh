#!/bin/sh
# Check module metadata for all modules listed in scripts/modules.txt.
# Membership in scripts/modules.txt must match `git ls-files '*go.mod'` exactly.
set -eu

list=scripts/modules.txt
[ -f "$list" ] || { echo "error: $list is missing" >&2; exit 1; }

failed=0
reject() {
	echo "error: $1" >&2
	failed=1
}

if [ ! -f LICENSE ] && [ ! -f LICENSE.md ] && [ ! -f LICENSE.txt ] && [ ! -f COPYING ]; then
	reject 'repository license is missing'
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/lib-release-check.XXXXXX")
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

directives() {
	awk -v d="$1" '
		$1 == d && $2 == "(" { block = 1; next }
		block && $1 == ")" { block = 0; next }
		block { print; next }
		$1 == d { $1 = ""; sub(/^ /, ""); print }
	'
}

checked=0
skipped_dev=0
while IFS= read -r row; do
	dir=$(printf '%s\n' "$row" | awk '{print $1}')
	tier=$(printf '%s\n' "$row" | awk '{print $2}')
	case "/$dir/" in
	//* | */../*)
		reject "module path must be inside the repository: $dir"
		continue
		;;
	esac
	if [ "$tier" = "dev" ]; then
		skipped_dev=$((skipped_dev + 1))
		continue
	fi
	checked=$((checked + 1))
	modfile=$dir/go.mod
	mod=$(go mod edit -print "$modfile") || { echo "error: checking release metadata: reading $modfile" >&2; exit 1; }
	path=$(printf '%s\n' "$mod" | directives module | awk '{print $1}')
	want=github.com/tmc/lib/$dir
	[ "$path" = "$want" ] || reject "$modfile: module path must be $want"
	for old in $(printf '%s\n' "$mod" | directives replace | awk '{print $1}'); do
		reject "$modfile: remove replacement for $old before release"
	done
	placeholders=$(printf '%s\n' "$mod" | directives require |
		awk '$2 == "v0.0.0" || $2 ~ /00010101000000-000000000000/ {print $1 "@" $2}')
	for dep in $placeholders; do
		reject "$modfile: ${dep%@*} has placeholder version ${dep#*@}"
	done
done <"$work/rows"

if [ "$checked" -eq 0 ]; then
	reject 'no released modules checked'
fi

if [ "$failed" -ne 0 ]; then
	exit 1
fi
echo "Release metadata checks passed ($checked released modules checked, $skipped_dev dev modules skipped)."
