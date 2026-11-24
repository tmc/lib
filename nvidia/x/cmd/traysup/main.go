// Command traysup runs a hardened loopback-only process supervisor for GPU
// development pods.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/tmc/lib/nvidia/x/host/traysup"
)

type stringListFlag []string

func (f *stringListFlag) String() string { return strings.Join(*f, ",") }
func (f *stringListFlag) Set(v string) error {
	for _, part := range strings.Split(v, ",") {
		if p := strings.TrimSpace(part); p != "" {
			*f = append(*f, p)
		}
	}
	return nil
}

func envOrDefault(key, def string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return def
}

func parseConfig(args []string, stderr io.Writer) (traysup.Config, error) {
	fs := flag.NewFlagSet("traysup", flag.ContinueOnError)
	fs.SetOutput(stderr)

	tierStr := fs.String("tier", envOrDefault("TRAYSUP_TIER", "kernel"), "fixed capability tier (observe|kernel|config|code)")
	addr := fs.String("addr", envOrDefault("TRAYSUP_ADDR", traysup.DefaultListenAddr), "loopback HTTP control listen address")
	allowNonLoopback := fs.Bool("allow-non-loopback", false, "explicitly allow binding a non-loopback address")
	tokenFile := fs.String("token-file", envOrDefault("TRAYSUP_TOKEN_FILE", ""), "path to write 0600 session bearer token")
	stateDir := fs.String("state-dir", envOrDefault("TRAYSUP_STATE_DIR", ""), "directory for generation.json stamps")
	cudaCompat := fs.String("cuda-compat", envOrDefault("TRAYSUP_CUDA_COMPAT", traysup.CUDACompatBase), "default cuda_compat mode (base|13.4|13.5)")
	maxPullBytes := fs.Int64("max-pull-bytes", traysup.DefaultMaxPullBytes, "maximum /pull artifact size in bytes")
	watchdog := fs.Duration("watchdog", traysup.DefaultWatchdogTimeout, "worker launch watchdog timeout")
	workerUID := fs.Int("worker-uid", -1, "optional worker UID for process separation (-1 to inherit)")
	workerGID := fs.Int("worker-gid", -1, "optional worker GID for process separation (-1 to inherit)")
	defaultProfile := fs.String("default-profile", "default", "default launch profile name")
	profileCmd := fs.String("profile-cmd", "", "optional space-separated default profile command")

	var allowPullDirs stringListFlag
	if envDirs := envOrDefault("TRAYSUP_ALLOW_PULL_DIR", ""); envDirs != "" {
		_ = allowPullDirs.Set(envDirs)
	}
	fs.Var(&allowPullDirs, "allow-pull-dir", "allowlisted destination root for /pull (repeatable or comma-separated)")

	var compatRoots stringListFlag
	if envRoots := envOrDefault("TRAYSUP_CUDA_COMPAT_ROOT", ""); envRoots != "" {
		_ = compatRoots.Set(envRoots)
	}
	fs.Var(&compatRoots, "cuda-compat-root", "root directory containing cuda-compat/<ver>/libcuda.so.1 (repeatable or comma-separated)")

	if err := fs.Parse(args); err != nil {
		return traysup.Config{}, err
	}

	tier, err := traysup.ParseTier(*tierStr)
	if err != nil {
		return traysup.Config{}, err
	}

	cfg := traysup.Config{
		Tier:              tier,
		ListenAddr:        *addr,
		AllowNonLoopback:  *allowNonLoopback,
		TokenFile:         *tokenFile,
		StateDir:          *stateDir,
		AllowPullDirs:     []string(allowPullDirs),
		MaxPullBytes:      *maxPullBytes,
		CUDACompatRoots:   []string(compatRoots),
		DefaultCUDACompat: *cudaCompat,
		WatchdogTimeout:   *watchdog,
		DefaultProfile:    *defaultProfile,
	}
	if *workerUID >= 0 {
		u := uint32(*workerUID)
		cfg.WorkerUID = &u
	}
	if *workerGID >= 0 {
		g := uint32(*workerGID)
		cfg.WorkerGID = &g
	}
	if fields := strings.Fields(*profileCmd); len(fields) > 0 {
		cfg.Profiles = map[string]traysup.LaunchProfile{
			*defaultProfile: {
				Argv:       fields,
				CUDACompat: *cudaCompat,
			},
		}
	}
	return cfg, nil
}

func run(ctx context.Context, args []string, stdout, stderr io.Writer) error {
	cfg, err := parseConfig(args, stderr)
	if err != nil {
		return err
	}
	sup, err := traysup.New(cfg)
	if err != nil {
		return err
	}
	// Never log the bearer token.
	fmt.Fprintf(stdout, "traysup: run_id=%s tier=%s addr=%s cuda_compat=%s\n",
		sup.RunID(), sup.Tier(), cfg.ListenAddr, cfg.DefaultCUDACompat)
	return sup.ListenAndServe(ctx)
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintf(os.Stderr, "traysup: %v\n", err)
		os.Exit(1)
	}
}
