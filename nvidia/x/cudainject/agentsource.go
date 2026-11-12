package cudainject

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/internal/cudainject"
)

const (
	agentOutput = "cupti_agent.so"
	agentScript = "build.sh"

	// sourceRevisionPrefix marks a revision derived from source content
	// rather than from a version control commit.
	sourceRevisionPrefix = "sources-"
)

// agentSources returns the embedded agent sources by file name.
var agentSources = sync.OnceValues(func() (map[string][]byte, error) {
	entries, err := cudainject.Sources.ReadDir("native")
	if err != nil {
		return nil, fmt.Errorf("cudainject: read embedded sources: %w", err)
	}
	files := make(map[string][]byte, len(entries))
	for _, e := range entries {
		data, err := cudainject.Sources.ReadFile("native/" + e.Name())
		if err != nil {
			return nil, fmt.Errorf("cudainject: read embedded sources: %w", err)
		}
		files[e.Name()] = data
	}
	return files, nil
})

// sourceDigests returns the hex SHA-256 of each file and the revision
// they add up to: "sources-" and the SHA-256 of one "name digest" line
// per file, in name order. build.sh computes the same value with
// sha256sum, so the two must change together.
func sourceDigests(files map[string][]byte) (map[string]string, string) {
	digests := make(map[string]string, len(files))
	names := make([]string, 0, len(files))
	for name, data := range files {
		sum := sha256.Sum256(data)
		digests[name] = hex.EncodeToString(sum[:])
		names = append(names, name)
	}
	sort.Strings(names)
	var list strings.Builder
	for _, name := range names {
		fmt.Fprintf(&list, "%s %s\n", name, digests[name])
	}
	sum := sha256.Sum256([]byte(list.String()))
	return digests, sourceRevisionPrefix + hex.EncodeToString(sum[:])
}

// SourceRevision returns the revision that BuildAgent, and the build.sh
// that WriteAgentSource writes, stamp into the agent they compile. It is
// "sources-" followed by a SHA-256 over the embedded agent sources, so it
// names their content and not a commit: two builds of this package report
// the same revision exactly when they embed the same agent sources.
func SourceRevision() (string, error) {
	files, err := agentSources()
	if err != nil {
		return "", err
	}
	_, revision := sourceDigests(files)
	return revision, nil
}

// IsSourceRevision reports whether revision has the form SourceRevision
// returns, as opposed to a version control revision.
func IsSourceRevision(revision string) bool {
	return strings.HasPrefix(revision, sourceRevisionPrefix)
}

// AgentArguments returns the compiler arguments BuildAgent runs for
// options, without creating a file. The compiler writes cupti_agent.so
// into options.Directory. options.Compiler is not used.
func AgentArguments(options BuildOptions) ([]string, error) {
	if !filepath.IsAbs(options.CUDAHome) || !filepath.IsAbs(options.Directory) {
		return nil, errors.New("cudainject: compiler, toolkit and directory must be absolute")
	}
	if (options.CUPTIInclude == "") != (options.CUPTILibrary == "") {
		return nil, errors.New("cudainject: CUPTI include and library directories must be supplied together")
	}
	if options.CUPTIInclude != "" && (!filepath.IsAbs(options.CUPTIInclude) || !filepath.IsAbs(options.CUPTILibrary)) {
		return nil, errors.New("cudainject: CUPTI directories must be absolute")
	}
	target := options.Target
	if target == "" {
		switch runtime.GOARCH {
		case "amd64":
			target = "x86_64-linux"
		case "arm64":
			target = "sbsa-linux"
		default:
			return nil, errors.New("cudainject: unsupported agent architecture")
		}
	}
	if target != "x86_64-linux" && target != "sbsa-linux" {
		return nil, errors.New("cudainject: unsupported agent target")
	}
	revision, err := SourceRevision()
	if err != nil {
		return nil, err
	}
	var args []string
	if options.CUPTIInclude != "" {
		// Explicit CUPTI inputs precede toolkit search paths; they are never guessed.
		args = append(args, "-I"+options.CUPTIInclude, "-L"+options.CUPTILibrary)
	}
	return append(args, "-std=c11", "-O2", "-fPIC", "-shared", `-DCUDAPROF_AGENT_REVISION="`+revision+`"`,
		"-I"+filepath.Join(options.CUDAHome, "targets", target, "include"), "-I"+filepath.Join(options.CUDAHome, "include"), "-I"+options.Directory,
		filepath.Join(options.Directory, "cupti_agent.c"), "-o", filepath.Join(options.Directory, agentOutput),
		"-L"+filepath.Join(options.CUDAHome, "targets", target, "lib"), "-L"+filepath.Join(options.CUDAHome, "lib64"), "-lcupti", "-lpthread"), nil
}

// WriteAgentSource creates the directory dir, which must not exist, and
// writes into it the embedded agent sources and build.sh, a POSIX shell
// script that compiles them into dir/cupti_agent.so with the arguments
// AgentArguments returns. The script needs a C11 compiler, a CUDA toolkit
// with CUPTI, and sha256sum or shasum; it needs no Go toolchain and no
// version control. It reads CC, CUDA_HOME, TARGET, and the pair
// CUPTI_INCLUDE and CUPTI_LIB from the environment.
//
// The script computes the revision it stamps from the files beside it, so
// an agent built from edited sources does not report SourceRevision.
// WriteAgentSource returns SourceRevision.
func WriteAgentSource(dir string) (revision string, err error) {
	if !filepath.IsAbs(dir) {
		return "", errors.New("cudainject: source directory must be absolute")
	}
	if err := os.Mkdir(dir, 0700); err != nil {
		return "", fmt.Errorf("cudainject: create source directory: %w", err)
	}
	_, revision, err = writeAgentSource(dir)
	return revision, err
}

// writeAgentSource writes the sources and build.sh into the existing
// directory dir and returns each source's digest and their revision.
func writeAgentSource(dir string) (digests map[string]string, revision string, err error) {
	files, err := agentSources()
	if err != nil {
		return nil, "", err
	}
	digests, revision = sourceDigests(files)
	names := make([]string, 0, len(files))
	for name, data := range files {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
			return nil, "", fmt.Errorf("cudainject: write agent source: %w", err)
		}
		names = append(names, name)
	}
	sort.Strings(names)
	script := strings.ReplaceAll(buildScript, "@SOURCES@", strings.Join(names, " "))
	if err := os.WriteFile(filepath.Join(dir, agentScript), []byte(script), 0700); err != nil {
		return nil, "", fmt.Errorf("cudainject: write build script: %w", err)
	}
	return digests, revision, nil
}

// buildScript is build.sh. @SOURCES@ is the source file names in the
// order sourceDigests lists them. Its compiler arguments are those of
// AgentArguments; TestBuildScriptMatchesAgentArguments holds the two
// together.
const buildScript = `#!/bin/sh
# build.sh compiles the cudaprof CUPTI agent, cupti_agent.c, into
# cupti_agent.so beside this script. It was written by "cudaprof agent"
# and needs only a C11 compiler, a CUDA toolkit with CUPTI, and
# sha256sum or shasum: no Go toolchain and no version control.
#
# Usage:
#
#	[CC=cc] [CUDA_HOME=/usr/local/cuda] [TARGET=sbsa-linux] \
#	[CUPTI_INCLUDE=dir CUPTI_LIB=dir] sh build.sh
#
# TARGET is the toolkit's target directory, x86_64-linux or sbsa-linux,
# and defaults to this machine's. CUPTI_INCLUDE and CUPTI_LIB name a
# CUPTI installed outside the toolkit and must be set together.
#
# The agent is stamped with a revision computed from the sources beside
# this script, so cudaprof can tell whether an agent was built from the
# sources that cudaprof itself carries.
set -eu

dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
: "${CUDA_HOME:=/usr/local/cuda}"
: "${CC:=cc}"

target=${TARGET:-$(uname -m)-linux}
case $target in
x86_64-linux) ;;
aarch64-linux | arm64-linux | sbsa-linux)
	# The toolkit names the server-class arm64 target sbsa-linux.
	target=sbsa-linux ;;
*)
	echo "build.sh: unsupported target $target; set TARGET to x86_64-linux or sbsa-linux" >&2
	exit 2 ;;
esac

if ! command -v "$CC" >/dev/null 2>&1; then
	echo "build.sh: C compiler $CC not found; set CC" >&2
	exit 2
fi

case ${CUPTI_INCLUDE:+i}${CUPTI_LIB:+l} in
i | l)
	echo "build.sh: CUPTI_INCLUDE and CUPTI_LIB must be set together" >&2
	exit 2 ;;
esac

found=
for inc in ${CUPTI_INCLUDE:+"$CUPTI_INCLUDE"} "$CUDA_HOME/targets/$target/include" "$CUDA_HOME/include"; do
	if [ -f "$inc/cupti.h" ]; then
		found=$inc
		break
	fi
done
if [ -z "$found" ]; then
	echo "build.sh: cupti.h not found in ${CUPTI_INCLUDE:+$CUPTI_INCLUDE, }$CUDA_HOME/targets/$target/include or $CUDA_HOME/include; set CUDA_HOME to a CUDA toolkit, or CUPTI_INCLUDE and CUPTI_LIB to a CUPTI installed outside it" >&2
	exit 2
fi

if command -v sha256sum >/dev/null 2>&1; then
	sum=sha256sum
elif command -v shasum >/dev/null 2>&1; then
	sum="shasum -a 256"
else
	echo "build.sh: sha256sum or shasum is needed to stamp the agent with its source revision; cudaprof agent -build stamps it without either" >&2
	exit 2
fi
# One "name digest" line per source, in this order, hashed again:
# the same value cudaprof computes from the sources it carries.
revision=sources-$(cd "$dir" && $sum @SOURCES@ | sed 's/^\([0-9a-f]*\) [ *]\(.*\)$/\2 \1/' | $sum | sed 's/ .*//')

set -- -std=c11 -O2 -fPIC -shared "-DCUDAPROF_AGENT_REVISION=\"$revision\"" \
	"-I$CUDA_HOME/targets/$target/include" "-I$CUDA_HOME/include" "-I$dir" \
	"$dir/cupti_agent.c" -o "$dir/cupti_agent.so" \
	"-L$CUDA_HOME/targets/$target/lib" "-L$CUDA_HOME/lib64" -lcupti -lpthread
if [ -n "${CUPTI_INCLUDE:-}" ]; then
	set -- "-I$CUPTI_INCLUDE" "-L$CUPTI_LIB" "$@"
fi

echo "$CC $*"
"$CC" "$@"
echo "built $dir/cupti_agent.so revision $revision"
`
