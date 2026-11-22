package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
)

const maxPreloadBytes = 4 << 20 // 4 MiB per preloaded text source file

// serveHooks allows tests to observe listener binding without polling or sleeps.
type serveHooks struct {
	onListen func(net.Addr)
}

func runServe(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer, hooks serveHooks) int {
	var (
		useStdio  bool
		listen    string
		rootDir   string
		profile   string
		bundleDir string
	)
	f := flag.NewFlagSet("cudalsp serve", flag.ContinueOnError)
	f.SetOutput(stderr)
	f.BoolVar(&useStdio, "stdio", false, "serve LSP 3.17 over stdin/stdout (default)")
	f.StringVar(&listen, "listen", "", "listen address (tcp:127.0.0.1:8714 or unix:/path/to.sock)")
	f.StringVar(&rootDir, "root", "", "workspace root directory to preload (Go, CUDA, Tile IR, PTX, SASS)")
	f.StringVar(&profile, "profile", "", "cudaprof/advise JSON report to attach at startup")
	f.StringVar(&bundleDir, "bundle-dir", "", "directory where cudalsp/exportBundle writes txtar archives")
	var opts cudalsp.EngineOptions
	analysisFlags(f, &opts)
	if err := f.Parse(args); err != nil {
		return handleFlagError(err, stderr)
	}
	if f.NArg() != 0 {
		fmt.Fprintf(stderr, "cudalsp serve: unexpected positional arguments: %v\n", f.Args())
		return exitError
	}
	if useStdio && strings.TrimSpace(listen) != "" {
		fmt.Fprintln(stderr, "cudalsp serve: --stdio and --listen are mutually exclusive")
		return exitError
	}

	addr := "stdio"
	if strings.TrimSpace(listen) != "" {
		addr = strings.TrimSpace(listen)
	}
	network, _, err := cudalsp.ValidateListenAddr(addr)
	if err != nil {
		fmt.Fprintf(stderr, "cudalsp serve: %v\n", err)
		return exitError
	}

	if rootDir != "" {
		absRoot, err := filepath.Abs(rootDir)
		if err != nil {
			fmt.Fprintf(stderr, "cudalsp serve: resolve root %q: %v\n", rootDir, err)
			return exitError
		}
		rootDir = absRoot
	}
	if bundleDir != "" {
		absBundle, err := filepath.Abs(bundleDir)
		if err != nil {
			fmt.Fprintf(stderr, "cudalsp serve: resolve bundle-dir %q: %v\n", bundleDir, err)
			return exitError
		}
		bundleDir = absBundle
	}

	var (
		profMu      sync.RWMutex
		rawProfiles = make(map[string][]byte)
	)
	getRawProfiles := func() map[string][]byte {
		profMu.RLock()
		defer profMu.RUnlock()
		cp := make(map[string][]byte, len(rawProfiles))
		for k, v := range rawProfiles {
			cp[k] = v
		}
		return cp
	}

	opts.BundleExporter = newBundleExporter(rootDir, bundleDir, getRawProfiles)
	eng := cudalsp.NewEngine(opts)

	if rootDir != "" {
		if err := preloadWorkspace(eng, rootDir); err != nil {
			fmt.Fprintf(stderr, "cudalsp serve: %v\n", err)
			return exitError
		}
	}

	if profile != "" {
		prof, raw, err := attachProfileFile(eng, profile)
		if err != nil {
			fmt.Fprintf(stderr, "cudalsp serve: %v\n", err)
			return exitError
		}
		profMu.Lock()
		rawProfiles[prof.ID] = raw
		profMu.Unlock()
	}

	cfg := cudalsp.ServerConfig{
		Name:              "cudalsp",
		Version:           "0.1.0",
		CorrectnessRunner: staticCorrectness,
	}
	if network != "stdio" {
		cfg.ReadProfile = func(path string) ([]byte, error) {
			if rootDir == "" {
				return nil, fmt.Errorf("socket profile reads require --root or inline report JSON")
			}
			if filepath.IsAbs(path) {
				rel, err := filepath.Rel(rootDir, path)
				if err != nil {
					return nil, err
				}
				path = rel
			}
			root, err := os.OpenRoot(rootDir)
			if err != nil {
				return nil, err
			}
			defer root.Close()
			return root.ReadFile(path)
		}
	}
	srv := cudalsp.NewServer(eng, cfg)

	if network == "stdio" {
		if err := srv.ServeStream(ctx, stdin, stdout); err != nil && !errors.Is(err, context.Canceled) {
			fmt.Fprintf(stderr, "cudalsp serve: %v\n", err)
			return exitError
		}
		return exitOK
	}

	ln, err := cudalsp.Listen(addr)
	if err != nil {
		fmt.Fprintf(stderr, "cudalsp serve: %v\n", err)
		return exitError
	}
	if hooks.onListen != nil {
		hooks.onListen(ln.Addr())
	}
	fmt.Fprintf(stderr, "cudalsp: listening on %s\n", ln.Addr())
	if err := srv.ServeListener(ctx, ln); err != nil && !errors.Is(err, context.Canceled) {
		fmt.Fprintf(stderr, "cudalsp serve: %v\n", err)
		return exitError
	}
	return exitOK
}

func isPreloadLanguage(lang cudalsp.Language) bool {
	switch lang {
	case cudalsp.LangGo, cudalsp.LangCUDA, cudalsp.LangTileIR, cudalsp.LangPTX, cudalsp.LangSASS:
		return true
	default:
		return false
	}
}

func preloadWorkspace(eng *cudalsp.Engine, rootDir string) error {
	info, err := os.Stat(rootDir)
	if err != nil {
		return fmt.Errorf("stat workspace root %q: %w", rootDir, err)
	}
	if !info.IsDir() {
		return fmt.Errorf("workspace root %q is not a directory", rootDir)
	}

	return filepath.WalkDir(rootDir, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return fmt.Errorf("walk %q: %w", path, walkErr)
		}
		name := d.Name()
		if d.IsDir() {
			if path != rootDir && (strings.HasPrefix(name, ".") || name == "vendor" || name == "node_modules") {
				return filepath.SkipDir
			}
			return nil
		}
		if !d.Type().IsRegular() {
			return nil
		}
		uri := cudalsp.URIForPath(path)
		if !isPreloadLanguage(cudalsp.DetectLanguage(uri, "")) {
			return nil
		}
		fi, err := d.Info()
		if err != nil {
			return fmt.Errorf("stat %q: %w", path, err)
		}
		if fi.Size() > maxPreloadBytes {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return fmt.Errorf("read %q: %w", path, err)
		}
		eng.OpenDocument(uri, "", 1, string(data))
		return nil
	})
}
