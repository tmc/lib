#!/bin/bash
# all.bash vets every tracked Go module.
# Leaf modules (no unreplaced github.com/tmc/lib/* requires) are vetted
# standalone with GOWORK=off; modules that require sibling repository modules
# without committed replace directives are vetted against a hermetic temporary
# go.work covering the tracked repository modules.
# With the nvidia module it also runs the kernel budget tests in
# nvidia/x/compile/budget.
#
# Unless ALLBASH_PKGTESTS=0, it also runs go test -short on each package of
# the checked modules that differs from a base ref or that depends, perhaps
# only in its tests, on a package that does, and it runs all the tests in
# nvidia/x/compile/budget rather than only TestKernelSites and
# TestKernelBudgets. The base is $ALLBASH_BASE, or else the merge base of
# HEAD and private/main (or origin/main). Uncommitted and untracked files
# count as changes. Under heavy load (1-minute load average above 40) the
# tests run with -p 4 and a longer timeout.
#
# Usage: ./all.bash [moduledir...]
#
# A module whose go.mod has a local replace target or sibling module that does
# not exist is reported as SKIP, not PASS; for nvidia the kernel budget tests
# are then not run. The summary counts always sum to the number of checks:
# one per module, one for the kernel budget tests when they run, and one per
# module with packages to test.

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

# sibling_requires prints github.com/tmc/lib/<rel> paths required by $1/go.mod
# that are not locally replaced in $1/go.mod.
sibling_requires() {
	local dir=$1
	awk '
		/^[[:space:]]*\/\// { next }
		$1 == "replace" && $2 == "(" { in_rep = 1; next }
		in_rep && $1 == ")" { in_rep = 0; next }
		in_rep && NF >= 3 { rep[$1] = 1; next }
		$1 == "replace" && NF >= 4 { rep[$2] = 1; next }
		$1 == "require" && $2 == "(" { in_req = 1; next }
		in_req && $1 == ")" { in_req = 0; next }
		in_req && $1 ~ /^github\.com\/tmc\/lib\// { req[$1] = 1; next }
		$1 == "require" && $2 ~ /^github\.com\/tmc\/lib\// { req[$2] = 1; next }
		END {
			for (m in req) {
				if (!(m in rep)) {
					sub(/^github\.com\/tmc\/lib\//, "", m)
					print m
				}
			}
		}
	' "$dir/go.mod" | sort
}

# gpu_package_timeout prints the per-package test timeout budget for GPU
# hardware sweeps. Package budgets belong here rather than in per-test timeouts.
gpu_package_timeout() {
	case "$1" in
	nvidia/x/nn/hostemu|./x/nn/hostemu)
		echo "6m"
		;;
	nvidia/x/obs/diag/icacheprobe|./x/obs/diag/icacheprobe)
		echo "4m"
		;;
	nvidia/x/obs/diag/errbound/plant|./x/obs/diag/errbound/plant)
		echo "10m"
		;;
	nvidia/x/tile/mega|./x/tile/mega)
		echo "6m"
		;;
	*)
		echo "2m"
		;;
	esac
}

# load1 prints the integer part of the 1-minute load average.
load1() {
	uptime | sed 's/.*load averages*: *//' | tr -d , | awk '{ printf "%d\n", $1 }'
}

# test_flags prints go test flags for the package tests, scaled for load.
test_flags() {
	if [ "$(load1)" -gt 40 ]; then
		echo "-p 4 -timeout 40m"
	else
		echo "-timeout 10m"
	fi
}

# pkgtest_base prints the base ref for the package tests, or nothing.
pkgtest_base() {
	local ref
	if [ -n "${ALLBASH_BASE:-}" ]; then
		git rev-parse --verify -q "$ALLBASH_BASE^{commit}"
		return
	fi
	for ref in private/main origin/main; do
		if git rev-parse --verify -q "$ref^{commit}" >/dev/null; then
			git merge-base HEAD "$ref"
			return
		fi
	done
}

# changed_dirs prints the repository-relative directories, without any
# testdata suffix, of files that differ from commit $1, including uncommitted
# and untracked files.
changed_dirs() {
	{
		git diff --name-only "$1" --
		git ls-files --others --exclude-standard
	} | while read -r f; do
		d=$(dirname "$f")
		echo "${d%%/testdata*}"
	done | sort -u
}

# test_pkgs prints "moduledir importpath" for each package of workspace $1,
# whose modules are the remaining arguments, whose directory is one of the
# repository-relative directories in file $2, or which depends on such a
# package, perhaps from another module and perhaps only through its tests.
test_pkgs() {
	local gowork=$1 dirs=$2 root m pats=()
	shift 2
	root=$(pwd -P)
	for m in "$@"; do
		pats+=("./$m/...")
	done
	GOWORK="$gowork" go list -e -f '{{.Dir}} {{with .Module}}{{.Dir}}{{end}} {{.ImportPath}}{{range .Deps}} {{.}}{{end}}{{range .TestImports}} {{.}}{{end}}{{range .XTestImports}} {{.}}{{end}}' "${pats[@]}" |
		awk -v root="$root/" '
			FILENAME == ARGV[1] { dirs[root $0] = 1; next }
			{ line[FNR] = $0 }
			$1 in dirs { changed[$3] = 1 }
			END {
				for (i = 1; i in line; i++) {
					n = split(line[i], f, " ")
					for (j = 3; j <= n; j++) {
						if (f[j] in changed) {
							print substr(f[2], length(root) + 1), f[3]
							break
						}
					}
				}
			}
		' "$dirs" -
}

ALL_BASH_WORKDIR=""
cleanup_all_bash() {
	[ -n "$ALL_BASH_WORKDIR" ] && rm -rf "$ALL_BASH_WORKDIR"
}

main() {
	cd "$(dirname "$0")" || exit 2
	local root all mods m pass=0 fail=0 skip=0 n=0 t0 out target sib missing_sib workfile vet_gowork
	local wsmods pkgtests base dirs pkglist pkgs budget_run
	root=$(pwd -P)
	cd "$root" || exit 2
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

	ALL_BASH_WORKDIR=$(mktemp -d "${TMPDIR:-/tmp}/all-bash-work.XXXXXX") || exit 2
	trap cleanup_all_bash EXIT
	workfile="$ALL_BASH_WORKDIR/go.work"
	wsmods=""
	for m in $all; do
		[ -n "$(missing_replace_target "$m")" ] || wsmods="$wsmods $m"
	done
	if [ -f "$root/scripts/gowork.sh" ]; then
		bash "$root/scripts/gowork.sh" --root "$root" --out "$workfile" --all >/dev/null || exit 2
	else
		{
			echo "go 1.27.0"
			echo
			echo "use ("
			for m in $wsmods; do
				printf '\t"%s/%s"\n' "$root" "$m"
			done
			echo ")"
		} >"$workfile"
	fi

	pkgtests=${ALLBASH_PKGTESTS:-1}
	[ "$pkgtests" = 0 ] || pkgtests=1
	budget_run='^(TestKernelSites|TestKernelBudgets)$'
	if [ "$pkgtests" = 1 ]; then
		budget_run=.
		dirs="$ALL_BASH_WORKDIR/changed"
		base=$(pkgtest_base)
		if [ -z "$base" ]; then
			echo "all.bash: no base ref for package tests; set ALLBASH_BASE or ALLBASH_PKGTESTS=0"
			exit 2
		fi
		changed_dirs "$base" >"$dirs"
		pkglist="$ALL_BASH_WORKDIR/pkgs"
		: >"$pkglist"
		if grep -qvx . "$dirs"; then
			# shellcheck disable=SC2086
			test_pkgs "$workfile" "$dirs" $wsmods >"$pkglist"
		fi
		echo "all.bash: package tests against $(git rev-parse --short "$base"): $(wc -l <"$dirs" | tr -d ' ') changed directories, $(wc -l <"$pkglist" | tr -d ' ') packages to test"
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
		missing_sib=""
		vet_gowork="off"
		has_sib=0
		for sib in $(sibling_requires "$m"); do
			has_sib=1
			if [ ! -f "$sib/go.mod" ]; then
				missing_sib="$sib"
				break
			fi
		done
		if [ -n "$missing_sib" ]; then
			echo "SKIP  $m  (missing sibling module $missing_sib)"
			skip=$((skip + 1))
			continue
		fi
		if [ "$has_sib" -eq 1 ]; then
			mod_work="$ALL_BASH_WORKDIR/go.work.$(printf '%s' "$m" | tr '/' '_')"
			if [ -f "$root/scripts/gowork.sh" ]; then
				vet_gowork=$(bash "$root/scripts/gowork.sh" --root "$root" --out "$mod_work" "$m") || {
					echo "FAIL  $m  (per-module workspace)"
					fail=$((fail + 1))
					continue
				}
			else
				vet_gowork="$workfile"
			fi
		fi
		t0=$(date +%s)
		if out=$(cd "$m" && GOWORK="$vet_gowork" go vet ./... 2>&1); then
			echo "PASS  $m  $(($(date +%s) - t0))s"
			pass=$((pass + 1))
		else
			echo "FAIL  $m"
			echo "$out" | head -20 | sed 's/^/    /'
			fail=$((fail + 1))
		fi
		if [ "$pkgtests" = 1 ]; then
			pkgs=$(awk -v m="$m" '$1 == m { print $2 }' "$pkglist")
			if [ -n "$pkgs" ]; then
				n=$((n + 1))
				t0=$(date +%s)
				# shellcheck disable=SC2046,SC2086
				if out=$(cd "$m" && GOWORK="$vet_gowork" go test -short $(test_flags) $pkgs 2>&1); then
					echo "PASS  $m  $(echo "$pkgs" | wc -l | tr -d ' ') changed packages  $(($(date +%s) - t0))s"
					pass=$((pass + 1))
				else
					echo "FAIL  $m  changed packages"
					echo "$out" | grep -E -e '--- FAIL' -e '^(FAIL|panic:)' -e '_test\.go:[0-9]+:' | sed -n '1,40s/^/    /p'
					fail=$((fail + 1))
				fi
			fi
		fi
		[ "$m" = nvidia ] || continue
		# The kernel budget tests read files outside the nvidia module,
		# such as kernels under examples/, which the go command's test
		# cache does not see: a cached pass would miss a kernel added
		# there. -count=1 runs them every time.
		n=$((n + 1))
		t0=$(date +%s)
		# shellcheck disable=SC2046
		if out=$(cd nvidia && GOWORK="$vet_gowork" go test -count=1 -run "$budget_run" $(test_flags) ./x/compile/budget 2>&1); then
			echo "PASS  nvidia/x/compile/budget kernel budgets  $(($(date +%s) - t0))s"
			pass=$((pass + 1))
		else
			echo "FAIL  nvidia/x/compile/budget kernel budgets"
			# Drop the coverage table and the refusals the inventory
			# expects, so that the errors show.
			echo "$out" | grep -Ev 'refused, as the inventory expects|occurrences by area|^ +area +shipped|^ +[^ ]+ +[0-9]+ +[0-9]+ +[0-9]+' |
				head -20 | sed 's/^/    /'
			fail=$((fail + 1))
		fi
	done
	echo "all.bash: $pass passed, $fail failed, $skip skipped, $n checks"
	[ "$fail" -eq 0 ] && [ "$n" -gt 0 ]
}

[ "${BASH_SOURCE[0]}" = "$0" ] && main "$@"
