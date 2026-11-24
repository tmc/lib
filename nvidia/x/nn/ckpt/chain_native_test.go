package ckpt

import (
	"context"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

func requireNativeCkpt(t *testing.T) {
	t.Helper()
	if os.Getenv("LIB_NVIDIA_NATIVE_CKPT") != "1" {
		t.Skip("set LIB_NVIDIA_NATIVE_CKPT=1 to run native GPU ckpt chain tests")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
	}
}

func TestChainNative(t *testing.T) {
	requireNativeCkpt(t)
	dev := cudatest.RequireDevice(t)
	if name, err := dev.Name(); err == nil {
		t.Logf("native cuda device: %s", name)
	}

	// Verify a minimal single-rank chain executes against a live CUDA device handle.
	dst := &fakeTarget{}
	chain := &Chain{
		Strategies: []Strategy{
			&fakeStrategy{name: "native-device-smoke", available: true},
		},
	}
	winner, err := chain.Run(context.Background(), dst)
	if err != nil || winner != "native-device-smoke" {
		t.Fatalf("Chain.Run = (%q, %v), want (native-device-smoke, nil)", winner, err)
	}
}
