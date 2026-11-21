package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"

	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
)

const (
	exitOK    = 0
	exitCheck = 1
	exitError = 2
)

func main() {
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	os.Exit(run(ctx, os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

func run(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		printUsage(stderr)
		return exitError
	}
	switch args[0] {
	case "-h", "-help", "--help", "help":
		printUsage(stdout)
		return exitOK
	case "serve":
		return runServe(ctx, args[1:], stdin, stdout, stderr, serveHooks{})
	case "check":
		return runCheck(args[1:], stdout, stderr)
	case "correlate":
		return runCorrelate(args[1:], stdout, stderr)
	case "bundle":
		return runBundle(args[1:], stdout, stderr)
	default:
		fmt.Fprintf(stderr, "cudalsp: unknown subcommand %q\n\n", args[0])
		printUsage(stderr)
		return exitError
	}
}

func printUsage(w io.Writer) {
	fmt.Fprint(w, `Usage:
  cudalsp serve [--stdio | --listen addr] [--root dir] [--profile advise.json] [--bundle-dir dir]
  cudalsp check [--json] [--profile advise.json] file...
  cudalsp correlate [--json] [--profile advise.json] file:line[:col] [context-file...]
  cudalsp bundle --out out.txtar [--header text] [--profile advise.json] file...
`)
}

func handleFlagError(err error, stderr io.Writer) int {
	if errors.Is(err, flag.ErrHelp) {
		return exitOK
	}
	return exitError
}

// loadFileIntoEngine reads path from disk and opens it in eng, returning its
// workspace URI and resolved absolute path. CUBIN files use OpenCubin.
func loadFileIntoEngine(eng *cudalsp.Engine, path string) (uri, absPath string, err error) {
	absPath, err = filepath.Abs(path)
	if err != nil {
		return "", "", fmt.Errorf("resolve %q: %w", path, err)
	}
	data, err := os.ReadFile(absPath)
	if err != nil {
		return "", "", fmt.Errorf("read %q: %w", path, err)
	}
	uri = cudalsp.URIForPath(absPath)
	if cudalsp.DetectLanguage(uri, "") == cudalsp.LangCubin {
		vd, _, err := eng.OpenCubin(absPath, data, "file:"+absPath)
		if err != nil {
			return "", "", fmt.Errorf("open cubin %q: %w", path, err)
		}
		return vd.URI, absPath, nil
	}
	eng.OpenDocument(uri, "", 1, string(data))
	return uri, absPath, nil
}

// attachProfileFile reads a cudaprof/advise JSON report from disk and attaches
// it to eng, enforcing advise.Report.ValidateEvidence.
func attachProfileFile(eng *cudalsp.Engine, profilePath string) (*cudalsp.AttachedProfile, []byte, error) {
	absPath, err := filepath.Abs(profilePath)
	if err != nil {
		return nil, nil, fmt.Errorf("resolve profile %q: %w", profilePath, err)
	}
	data, err := os.ReadFile(absPath)
	if err != nil {
		return nil, nil, fmt.Errorf("read profile %q: %w", profilePath, err)
	}
	prof, _, err := eng.AttachProfile(filepath.Base(absPath), data, cudalsp.ProfileProvenance{
		Provenance: "file:" + absPath,
	})
	if err != nil {
		return nil, nil, fmt.Errorf("attach profile %q: %w", profilePath, err)
	}
	return prof, data, nil
}

func severityString(s cudalsp.DiagnosticSeverity) string {
	switch s {
	case cudalsp.SeverityError:
		return "error"
	case cudalsp.SeverityWarning:
		return "warning"
	case cudalsp.SeverityInformation:
		return "info"
	case cudalsp.SeverityHint:
		return "hint"
	default:
		return "unknown"
	}
}
