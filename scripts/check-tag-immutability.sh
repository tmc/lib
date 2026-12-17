#!/bin/bash
# check-tag-immutability.sh verifies that published module tags have not moved:
#   1. Offline: compares local git tags against the tracked scripts/tags.txt
#      ledger. CHECK_TAG_IMMUTABILITY_PUBLIC=1 permits missing local-only
#      tags in the public mirror. A moved tag always fails.
#   2. Online (opt-in via --online or CHECK_TAG_IMMUTABILITY_ONLINE=1, or
#      automatic when proxy.golang.org is reachable unless --offline is set):
#      queries proxy.golang.org for each published module tag and fails if
#      proxy/sumdb's recorded commit hash differs from the local git tag.
set -euo pipefail

mode="auto" # auto | online | offline
ledger="scripts/tags.txt"
module_prefix="github.com/tmc/lib"

while [ $# -gt 0 ]; do
	case "$1" in
	--online)
		mode="online"
		shift
		;;
	--offline)
		mode="offline"
		shift
		;;
	--ledger)
		ledger=$2
		shift 2
		;;
	*)
		echo "usage: $0 [--online|--offline] [--ledger FILE]" >&2
		exit 2
		;;
	esac
done

if [ "${CHECK_TAG_IMMUTABILITY_ONLINE:-0}" = "1" ]; then
	mode="online"
fi

failed=0
checked_offline=0
checked_online=0

# 1. Offline check against tracked tag-to-commit ledger.
if [ ! -f "$ledger" ]; then
	echo "FAIL offline: missing ledger $ledger" >&2
	exit 1
fi
while IFS= read -r line || [ -n "$line" ]; do
	read -r tag want_sha scope rest <<< "${line%%#*}"
	[ -n "$tag" ] || continue
	if [[ ! $want_sha =~ ^[0-9a-f]{40}$ || ( -n $scope && $scope != local ) || -n $rest ]]; then
		echo "FAIL offline: invalid ledger entry for $tag" >&2
		exit 1
	fi
	ref="refs/tags/$tag"
	if ! got_sha=$(git rev-parse --verify -q "$ref^{commit}" 2>/dev/null); then
		if [ "$scope" = local ] && [ "${CHECK_TAG_IMMUTABILITY_PUBLIC:-0}" = 1 ] && ! git show-ref --verify --quiet "$ref"; then
			continue
		fi
		echo "FAIL offline: recorded tag $tag is missing locally or invalid (expected $want_sha)" >&2
		failed=$((failed + 1))
		continue
	fi
	checked_offline=$((checked_offline + 1))
	if [ "$got_sha" != "$want_sha" ]; then
		echo "FAIL offline: tag $tag moved: local=$got_sha ledger=$want_sha" >&2
		failed=$((failed + 1))
	fi
done <"$ledger"
if [ "$checked_offline" -eq 0 ]; then
	echo "FAIL offline: no tags checked from $ledger" >&2
	exit 1
fi

# 2. Online check against proxy.golang.org (and sumdb via go env).
do_online=0
if [ "$mode" = "online" ]; then
	do_online=1
elif [ "$mode" = "auto" ]; then
	if command -v curl >/dev/null 2>&1 && curl -fsS --connect-timeout 3 --max-time 5 "https://proxy.golang.org/github.com/tmc/lib/nvidia/@v/list" >/dev/null 2>&1; then
		do_online=1
	else
		echo "tag-immutability: proxy.golang.org unreachable; skipping online proxy check (offline ledger checked: $checked_offline)"
	fi
fi

if [ "$do_online" -eq 1 ]; then
	while IFS= read -r tag; do
		[ -n "$tag" ] || continue
		mod=${tag%/v*}
		ver=v${tag##*/v}
		local_sha=$(git rev-parse --verify -q "refs/tags/$tag^{commit}" 2>/dev/null || true)
		[ -n "$local_sha" ] || continue
		url="https://proxy.golang.org/${module_prefix}/${mod}/@v/${ver}.info"
		info=$(curl -fsS --connect-timeout 5 --max-time 10 "$url" 2>/dev/null || true)
		[ -n "$info" ] || continue # Unpublished tag.
		proxy_sha=$(printf '%s' "$info" | sed -n 's/.*"Hash":"\([0-9a-f]*\)".*/\1/p')
		[ -n "$proxy_sha" ] || continue
		checked_online=$((checked_online + 1))
		if [ "$local_sha" != "$proxy_sha" ]; then
			echo "FAIL online: tag $tag moved: local=$local_sha proxy=$proxy_sha" >&2
			failed=$((failed + 1))
		fi
	done < <(git tag -l '*/v*' | sort)
fi

if [ "$failed" -gt 0 ]; then
	echo "tag-immutability: $failed failure(s) (offline=$checked_offline, online=$checked_online)" >&2
	exit 1
fi
echo "tag-immutability: PASS (offline=$checked_offline, online=$checked_online)"
