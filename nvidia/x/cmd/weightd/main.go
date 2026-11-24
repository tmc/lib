// Command weightd holds a safetensors checkpoint resident in GPU memory and
// serves cross-process attachments over a 0600 AF_UNIX socket (VMM POSIX_FD
// with SCM_RIGHTS) or legacy CUDA IPC manifest.
//
// Serve a checkpoint:
//
//	weightd -model /path/to/checkpoint -device 0 -sock /tmp/weightd-gpu0.sock
//
// Verify attach latency and SHA-256 digests:
//
//	weightd -check /tmp/weightd-gpu0.sock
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
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/weightipc"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, os.Args[1:], os.Stdout, os.Stderr, nil); err != nil {
		fmt.Fprintf(os.Stderr, "weightd: %v\n", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, args []string, stdout, stderr io.Writer, drv weightipc.Driver) error {
	fs := flag.NewFlagSet("weightd", flag.ContinueOnError)
	fs.SetOutput(stderr)

	modelDir := fs.String("model", "", "directory containing model.safetensors or model.safetensors.index.json")
	modelID := fs.String("model-id", "", "optional model identifier in manifest (defaults to basename of -model)")
	device := fs.Int("device", 0, "CUDA device ordinal")
	modeStr := fs.String("mode", string(weightipc.ModeVMM), "sharing mode: vmm (VMM POSIX_FD over SCM_RIGHTS) or ipc (CUipcMemHandle)")
	sockPath := fs.String("sock", "", "AF_UNIX socket path (mode 0600)")
	manifestPath := fs.String("manifest", "", "optional JSON manifest path (required for ipc mode if -sock is unset)")
	alignBytes := fs.Int64("align", weightipc.DefaultAlign, "per-tensor byte alignment inside the GPU slab")
	filterGlob := fs.String("filter", "", "optional tensor name glob filter (e.g. 'model.layers.0.*')")
	checkTarget := fs.String("check", "", "attach to a running weightd socket or manifest, verify digests, print latency, and exit")
	if err := fs.Parse(args); err != nil {
		return err
	}

	if *checkTarget != "" {
		return runCheck(*checkTarget, stdout, drv)
	}
	if *modelDir == "" {
		return errors.New("-model is required (or pass -check <socket-or-manifest>)")
	}

	mode := weightipc.Mode(*modeStr)
	if mode != weightipc.ModeVMM && mode != weightipc.ModeIPC {
		return fmt.Errorf("unsupported -mode %q (want vmm or ipc)", *modeStr)
	}
	sock := *sockPath
	manifest := *manifestPath
	if sock == "" && mode == weightipc.ModeVMM {
		sock = filepath.Join(os.TempDir(), fmt.Sprintf("weightd-gpu%d.sock", *device))
	}
	if manifest == "" && mode == weightipc.ModeIPC && sock == "" {
		manifest = filepath.Join(os.TempDir(), fmt.Sprintf("weightd-gpu%d.json", *device))
	}

	srv, err := weightipc.NewServer(weightipc.ServerConfig{
		Driver:        drv,
		DeviceOrdinal: *device,
		Mode:          mode,
		Access:        weightipc.AccessReadOnly,
		ModelID:       *modelID,
		AlignBytes:    *alignBytes,
	})
	if err != nil {
		return err
	}
	defer srv.Close()

	t0 := time.Now()
	if err := srv.LoadSafetensors(*modelDir, *filterGlob); err != nil {
		return err
	}
	loadDur := time.Since(t0)

	if manifest != "" {
		if err := srv.WriteManifest(manifest); err != nil {
			return err
		}
	}

	m := srv.Manifest()
	fmt.Fprintf(stdout, "ready mode=%s device=%d uuid=%s tensors=%d data=%.2fMiB slab=%.2fMiB sha256=%s load=%s\n",
		m.Mode, m.DeviceOrdinal, m.DeviceUUID, len(m.Tensors),
		float64(m.DataBytes)/(1<<20), float64(m.SlabBytes)/(1<<20),
		shortHex(m.SlabSHA256), loadDur.Round(time.Millisecond))
	if sock != "" {
		fmt.Fprintf(stdout, "export %s=%s\n", weightipc.EnvSocket, sock)
	}
	if manifest != "" {
		fmt.Fprintf(stdout, "export %s=%s\n", weightipc.EnvManifest, manifest)
	}

	if sock == "" {
		<-ctx.Done()
		return nil
	}

	serveErr := make(chan error, 1)
	go func() {
		serveErr <- srv.ServeUnix(sock)
	}()

	select {
	case <-ctx.Done():
		_ = srv.Close()
		return <-serveErr
	case err := <-serveErr:
		return err
	}
}

func runCheck(target string, stdout io.Writer, drv weightipc.Driver) error {
	var opts []weightipc.ClientOption
	if drv != nil {
		opts = append(opts, weightipc.WithDriver(drv))
	}
	// Separate attach latency from digest verification latency.
	opts = append(opts, weightipc.WithVerifyDigests(false))
	client, err := weightipc.Open(opts...)
	if err != nil {
		return err
	}
	defer client.Close()

	t0 := time.Now()
	att, err := client.Attach(target)
	if err != nil {
		return err
	}
	attachDur := time.Since(t0)
	defer att.Close()

	t1 := time.Now()
	if err := att.Verify(); err != nil {
		return fmt.Errorf("digest verification failed: %w", err)
	}
	verifyDur := time.Since(t1)

	m := att.Manifest()
	fmt.Fprintf(stdout, "ok mode=%s device=%d uuid=%s tensors=%d slab=%.2fMiB sha256=%s attach=%s verify=%s\n",
		m.Mode, m.DeviceOrdinal, m.DeviceUUID, len(m.Tensors),
		float64(m.SlabBytes)/(1<<20), shortHex(m.SlabSHA256),
		attachDur.Round(time.Microsecond), verifyDur.Round(time.Microsecond))
	return nil
}

func shortHex(s string) string {
	if len(s) > 12 {
		return s[:12]
	}
	return s
}
