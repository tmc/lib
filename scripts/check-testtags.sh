#!/bin/sh
# Compile the test packages behind every non-standard build tag in the tree.
# Fails closed if 0 tagged test targets are discovered or 0 builds succeed.
set -eu

list=scripts/modules.txt
[ -f "$list" ] || { echo "error: $list is missing" >&2; exit 1; }

work=$(mktemp -d "${TMPDIR:-/tmp}/lib-testtag-check.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 1' HUP INT TERM

known='aix|android|darwin|dragonfly|freebsd|hurd|illumos|ios|js|linux|netbsd|openbsd|plan9|solaris|wasip1|windows|unix|386|amd64|arm|arm64|loong64|mips|mips64|mips64le|mipsle|ppc64|ppc64le|riscv64|s390x|wasm|cgo|race|msan|asan|gc|gccgo|go1\.[0-9]+|ignore'
git ls-files '*_test.go' |
	while IFS= read -r f; do
		sed -n 's|^//go:build ||p' "$f" | sed "s|^|$f	|"
	done >"$work/constraints"
awk -F'\t' '{print $2}' "$work/constraints" | tr -c 'A-Za-z0-9_.' '\n' |
	grep -v '^$' | sort -u | grep -vxE "$known" >"$work/tags" || true

if [ ! -s "$work/tags" ]; then
	echo "error: 0 custom test build tags discovered (failing closed)" >&2
	exit 1
fi

sed -e 's/#.*//' -e '/^[[:space:]]*$/d' "$list" >"$work/rows"

: >"$work/failures"
built=0
while IFS= read -r tag; do
	grep -E "(^|[^A-Za-z0-9_!])$tag([^A-Za-z0-9_]|$)" "$work/constraints" >"$work/lines" || true
	awk -F'\t' '{print $1}' "$work/lines" | sed 's|/[^/]*$||' | sort -u >"$work/dirs"
	while IFS= read -r dir; do
		[ -n "$dir" ] || continue
		mod=$dir
		while [ "$mod" != "." ] && [ ! -f "$mod/go.mod" ]; do mod=$(dirname "$mod"); done
		[ "$mod" != "." ] || continue
		rel=$(printf '%s\n' "$dir" | sed "s|^$mod||; s|^/||")
		[ -n "$rel" ] || rel=.

		goos=$(awk -F'\t' -v d="$dir/" '$1 ~ "^"d {print $2}' "$work/lines" |
			tr -c 'A-Za-z0-9_' '\n' |
			grep -xE 'darwin|linux|windows' | sort -u || true)
		case $(printf '%s' "$goos" | wc -w | tr -d ' ') in
		0) goos=$(go env GOOS) ;;
		1) ;;
		*) goos=$(go env GOOS) ;;
		esac
		platforms=$(awk -v m="$mod" '$1 == m {print $4}' "$work/rows")
		case ",$platforms," in
		*",$goos/"*) ;;
		*)
			echo "skip $tag $dir ($mod does not claim $goos)"
			continue
			;;
		esac

		if awk -F'\t' -v d="$dir/" '$1 ~ "^"d {print $2}' "$work/lines" |
			grep -qE "(^|[^A-Za-z0-9_!])cgo([^A-Za-z0-9_]|$)"; then
			if [ "$(GOOS="$goos" go env CGO_ENABLED)" = 0 ]; then
				echo "skip $tag $dir (needs cgo; unavailable for $goos here)"
				continue
			fi
		fi
		gowork=$(bash scripts/gowork.sh --quiet --out "$work/go.work" "$mod" 2>/dev/null || echo "off")
		if (cd -P "$mod" && GOWORK="$gowork" GOOS="$goos" go test -tags "$tag" -run '^$' -count=1 "./$rel") >"$work/out" 2>&1; then
			echo "ok   $tag $dir ($goos)"
			built=$((built + 1))
		else
			echo "FAIL $tag $dir ($goos)"
			sed 's/^/     /' "$work/out"
			echo "$tag $dir $goos" >>"$work/failures"
		fi
	done <"$work/dirs"
done <"$work/tags"

if [ -s "$work/failures" ]; then
	echo "error: tagged test packages that do not build:" >&2
	sed 's/^/  /' "$work/failures" >&2
	exit 1
fi
if [ "$built" -eq 0 ]; then
	echo "error: 0 tagged test targets built (failing closed)" >&2
	exit 1
fi
echo "Every tagged test package builds ($built targets)."
