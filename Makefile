.PHONY: all build test check gowork platform-check testtag-check tag-immutability-check release-check

all: check build test

# Generate a developer go.work from scripts/modules.txt.
gowork:
	@bash scripts/gowork.sh --all --out go.work

build:
	@mods=$$(sed -e 's/#.*//' -e '/^[[:space:]]*$$/d' scripts/modules.txt | awk '{print $$1}') || exit 1; \
	[ -n "$$mods" ] || { echo "error: no modules found in scripts/modules.txt" >&2; exit 1; }; \
	total=$$(printf '%s\n' "$$mods" | wc -l | tr -d ' '); \
	work=$$(mktemp -d "$${TMPDIR:-/tmp}/lib-make-build.XXXXXX") || exit 1; \
	trap 'rm -rf "$$work"' EXIT; \
	done_n=0; \
	for dir in $$mods; do \
		echo "==> Building $$dir"; \
		gw=$$(bash scripts/gowork.sh --quiet --out "$$work/go.work" "$$dir" 2>/dev/null || echo "off"); \
		(cd -P "$$dir" && GOWORK="$$gw" go build ./...) || { \
			echo "error: failed in $$dir; $$((total - done_n - 1)) of $$total modules did not run" >&2; \
			exit 1; \
		}; \
		done_n=$$((done_n + 1)); \
	done; \
	echo "Built $$total modules."

test:
	@mods=$$(sed -e 's/#.*//' -e '/^[[:space:]]*$$/d' scripts/modules.txt | awk '{print $$1}') || exit 1; \
	[ -n "$$mods" ] || { echo "error: no modules found in scripts/modules.txt" >&2; exit 1; }; \
	total=$$(printf '%s\n' "$$mods" | wc -l | tr -d ' '); \
	work=$$(mktemp -d "$${TMPDIR:-/tmp}/lib-make-test.XXXXXX") || exit 1; \
	trap 'rm -rf "$$work"' EXIT; \
	done_n=0; \
	for dir in $$mods; do \
		echo "==> Testing $$dir"; \
		gw=$$(bash scripts/gowork.sh --quiet --out "$$work/go.work" "$$dir" 2>/dev/null || echo "off"); \
		(cd -P "$$dir" && GOWORK="$$gw" go test ./...) || { \
			echo "error: failed in $$dir; $$((total - done_n - 1)) of $$total modules did not run" >&2; \
			exit 1; \
		}; \
		done_n=$$((done_n + 1)); \
	done; \
	echo "Tested $$total modules."

check:
	@work=$$(mktemp -d "$${TMPDIR:-/tmp}/lib-make-check.XXXXXX") || exit 1; \
	trap 'rm -rf "$$work"' EXIT; \
	sed -e 's/#.*//' -e '/^[[:space:]]*$$/d' scripts/modules.txt | awk '{print $$1}' | sort >"$$work/listed"; \
	git ls-files '*go.mod' | while IFS= read -r f; do dirname "$$f"; done | sort >"$$work/tracked"; \
	if ! cmp -s "$$work/listed" "$$work/tracked"; then \
		echo "error: scripts/modules.txt does not match tracked go.mod files" >&2; \
		comm -23 "$$work/listed" "$$work/tracked" | sed 's/^/  orphan row in modules.txt: /' >&2; \
		comm -13 "$$work/listed" "$$work/tracked" | sed 's/^/  missing row in modules.txt: /' >&2; \
		exit 1; \
	fi; \
	total=$$(wc -l <"$$work/listed" | tr -d ' '); \
	echo "scripts/modules.txt matches all $$total tracked modules."
	@files=$$(git ls-files --cached --others --exclude-standard '*.go') || exit 1; \
	printf '%s\n' "$$files" | while IFS= read -r f; do \
		[ -f "$$f" ] || continue; \
		dir=$$(dirname "$$f"); \
		found=0; \
		while [ "$$dir" != "." ] && [ "$$dir" != "/" ]; do \
			if [ -f "$$dir/go.mod" ]; then \
				found=1; \
				break; \
			fi; \
			dir=$$(dirname "$$dir"); \
		done; \
		if [ $$found -eq 0 ]; then \
			echo "error: $$f is not part of any module"; \
			exit 1; \
		fi; \
	done || exit 1; \
	echo "All Go files belong to a module."

platform-check:
	@sh scripts/check-platforms.sh

testtag-check:
	@sh scripts/check-testtags.sh

tag-immutability-check:
	@bash scripts/check-tag-immutability.sh

release-check: check platform-check testtag-check tag-immutability-check
	@sh scripts/check-release.sh
