package checkpoint

import (
	"context"
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"math"
	"path/filepath"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestClientValidation(t *testing.T) {
	c := NewClient()
	ctx := context.Background()

	// Invalid PIDs must fail before touching libcuda.
	for _, pid := range []int{-1, 0, math.MaxInt32 + 1} {
		if err := c.Lock(ctx, pid, 0); err == nil {
			t.Errorf("Lock(pid=%d): expected error", pid)
		}
		if err := c.Checkpoint(ctx, pid); err == nil {
			t.Errorf("Checkpoint(pid=%d): expected error", pid)
		}
		if err := c.Restore(ctx, pid, nil); err == nil {
			t.Errorf("Restore(pid=%d): expected error", pid)
		}
		if err := c.Unlock(ctx, pid); err == nil {
			t.Errorf("Unlock(pid=%d): expected error", pid)
		}
		if _, err := c.State(ctx, pid); err == nil {
			t.Errorf("State(pid=%d): expected error", pid)
		}
		if _, err := c.RestoreThreadID(ctx, pid); err == nil {
			t.Errorf("RestoreThreadID(pid=%d): expected error", pid)
		}
	}

	// Lock timeout encoding edge cases.
	timeoutCases := []struct {
		name    string
		timeout time.Duration
		want    uint32
		wantErr bool
	}{
		{"zero_no_timeout", 0, 0, false},
		{"sub_millisecond_rounds_up", 100 * time.Microsecond, 1, false},
		{"one_millisecond", time.Millisecond, 1, false},
		{"five_seconds", 5 * time.Second, 5000, false},
		{"negative", -time.Millisecond, 0, true},
		{"overflow", maxLockTimeout + time.Millisecond, 0, true},
	}
	for _, tc := range timeoutCases {
		t.Run("timeout/"+tc.name, func(t *testing.T) {
			got, err := encodeLockTimeout(tc.timeout)
			if tc.wantErr {
				if err == nil {
					t.Errorf("encodeLockTimeout(%s) = %d, want error", tc.timeout, got)
				}
				return
			}
			if err != nil {
				t.Fatalf("encodeLockTimeout(%s): unexpected error: %v", tc.timeout, err)
			}
			if got != tc.want {
				t.Errorf("encodeLockTimeout(%s) = %d, want %d", tc.timeout, got, tc.want)
			}
		})
	}

	// Cancelled context must fail before touching libcuda.
	cancelCtx, cancel := context.WithCancel(ctx)
	cancel()
	if err := c.Lock(cancelCtx, 123, time.Second); !errors.Is(err, context.Canceled) {
		t.Errorf("Lock(canceled) = %v, want context.Canceled", err)
	}

	// Invalid remap must fail before touching libcuda.
	if err := c.Restore(ctx, 123, []DeviceMap{{}}); err == nil {
		t.Errorf("Restore with zero UUID remap: expected error")
	}
}

func TestClientDriverErrorMapping(t *testing.T) {
	cases := []struct {
		name      string
		err       error
		wantIs    error
		wantNotIs error
	}{
		{
			name:      "symbol_missing_maps_to_unsupported",
			err:       &driver.SymbolError{Symbol: "cuCheckpointProcessLock"},
			wantIs:    cuda.ErrUnsupported,
			wantNotIs: cuda.ErrHardwarePending,
		},
		{
			name:      "driver_not_supported_maps_to_unsupported",
			err:       &driver.CallError{Func: "cuCheckpointProcessLock", Result: driver.ErrNotSupported},
			wantIs:    cuda.ErrUnsupported,
			wantNotIs: cuda.ErrHardwarePending,
		},
		{
			name:      "library_absent_maps_to_hardware_pending",
			err:       &driver.LibraryError{Library: "libcuda.so.1"},
			wantIs:    cuda.ErrHardwarePending,
			wantNotIs: cuda.ErrUnsupported,
		},
		{
			name:      "illegal_state_preserved",
			err:       &driver.CallError{Func: "cuCheckpointProcessUnlock", Result: driver.ErrIllegalState},
			wantIs:    driver.ErrIllegalState,
			wantNotIs: cuda.ErrUnsupported,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := classifyDriverError("test op", tc.err)
			if !errors.Is(got, tc.wantIs) {
				t.Errorf("classifyDriverError(%v) = %v, want errors.Is(_, %v)", tc.err, got, tc.wantIs)
			}
			if tc.wantNotIs != nil && errors.Is(got, tc.wantNotIs) {
				t.Errorf("classifyDriverError(%v) = %v, must not wrap %v", tc.err, got, tc.wantNotIs)
			}
		})
	}
}

func TestDriverCheckpointStructABI(t *testing.T) {
	// CUDA 12.8/13.0 cuda.h ABI oracle: all four CUcheckpoint*Args structs are
	// fixed 64-byte structures, CUcheckpointGpuPair is 32 bytes (two 16-byte UUIDs).
	if got := unsafe.Sizeof(driver.CheckpointLockArgs{}); got != 64 {
		t.Errorf("sizeof(CheckpointLockArgs) = %d, want 64", got)
	}
	if got := unsafe.Sizeof(driver.CheckpointCheckpointArgs{}); got != 64 {
		t.Errorf("sizeof(CheckpointCheckpointArgs) = %d, want 64", got)
	}
	if got := unsafe.Sizeof(driver.CheckpointRestoreArgs{}); got != 64 {
		t.Errorf("sizeof(CheckpointRestoreArgs) = %d, want 64", got)
	}
	if got := unsafe.Sizeof(driver.CheckpointUnlockArgs{}); got != 64 {
		t.Errorf("sizeof(CheckpointUnlockArgs) = %d, want 64", got)
	}
	if got := unsafe.Sizeof(driver.CheckpointGpuPair{}); got != 32 {
		t.Errorf("sizeof(CheckpointGpuPair) = %d, want 32", got)
	}
	if got := unsafe.Sizeof(driver.Uuid{}); got != 16 {
		t.Errorf("sizeof(driver.Uuid) = %d, want 16", got)
	}

	// State values must match driver.ProcessState constants.
	if int32(StateRunning) != int32(driver.ProcessStateRunning) ||
		int32(StateLocked) != int32(driver.ProcessStateLocked) ||
		int32(StateCheckpointed) != int32(driver.ProcessStateCheckpointed) ||
		int32(StateFailed) != int32(driver.ProcessStateFailed) ||
		int32(StateCheckpointing) != int32(driver.ProcessStateCheckpointing) ||
		int32(StateRestoring) != int32(driver.ProcessStateRestoring) {
		t.Errorf("State enum values diverge from driver.ProcessState")
	}
}

func TestBuildRestoreArgsPreservesTail(t *testing.T) {
	u1 := mustParseUUID(t, "GPU-11111111-1111-1111-1111-111111111111")
	u2 := mustParseUUID(t, "GPU-22222222-2222-2222-2222-222222222222")
	u3 := mustParseUUID(t, "GPU-33333333-3333-3333-3333-333333333333")
	u4 := mustParseUUID(t, "GPU-44444444-4444-4444-4444-4444444444a5")

	remap := []DeviceMap{
		{Old: u1, New: u2},
		{Old: u3, New: u4},
	}
	args, pairs, err := buildRestoreArgs(remap)
	if err != nil {
		t.Fatalf("buildRestoreArgs: %v", err)
	}
	if args.GpuPairsCount != 2 {
		t.Fatalf("GpuPairsCount = %d, want 2", args.GpuPairsCount)
	}
	if args.GpuPairs == 0 {
		t.Fatalf("GpuPairs pointer is 0")
	}

	// Verify args points to the backing pairs array and covers the tail element.
	if wantPtr := uintptr(unsafe.Pointer(&pairs[0])); args.GpuPairs != wantPtr {
		t.Fatalf("GpuPairs = 0x%x, want 0x%x", args.GpuPairs, wantPtr)
	}
	if len(pairs) < int(args.GpuPairsCount) {
		t.Fatalf("backing pairs len = %d < GpuPairsCount %d", len(pairs), args.GpuPairsCount)
	}
	active := pairs[:args.GpuPairsCount]
	if len(active) != 2 {
		t.Fatalf("active pairs len = %d, want 2", len(active))
	}
	if active[0].OldUuid.Bytes != [16]byte(u1) || active[0].NewUuid.Bytes != [16]byte(u2) {
		t.Errorf("active[0] mismatch: %+v", active[0])
	}
	if active[1].OldUuid.Bytes != [16]byte(u3) || active[1].NewUuid.Bytes != [16]byte(u4) {
		t.Errorf("active[1] mismatch: %+v", active[1])
	}
	if gotTail := active[1].NewUuid.Bytes[15]; gotTail != 0xa5 {
		t.Errorf("tail byte NewUuid.Bytes[15] = 0x%02x, want 0xa5", gotTail)
	}
}

func TestNoByValueLargeStructCalls(t *testing.T) {
	// Verify via AST that every call to driver.CheckpointProcess{Lock,Checkpoint,Restore,Unlock}
	// passes the args struct by pointer (&args), never by value.
	fset := token.NewFileSet()
	matches, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatalf("glob: %v", err)
	}
	checked := 0
	for _, name := range matches {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, name, nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		ast.Inspect(f, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := call.Fun.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			pkg, ok := sel.X.(*ast.Ident)
			if !ok || pkg.Name != "driver" {
				return true
			}
			switch sel.Sel.Name {
			case "CheckpointProcessLock", "CheckpointProcessCheckpoint", "CheckpointProcessRestore", "CheckpointProcessUnlock":
				checked++
				if len(call.Args) != 2 {
					t.Errorf("%s: %s has %d args, want 2", name, sel.Sel.Name, len(call.Args))
					return true
				}
				u, ok := call.Args[1].(*ast.UnaryExpr)
				if !ok || u.Op != token.AND {
					t.Errorf("%s: %s must pass pointer (&args) to avoid purego >8-byte struct truncation", name, sel.Sel.Name)
				}
			}
			return true
		})
	}
	if checked != 4 {
		t.Errorf("checked %d driver.CheckpointProcess* calls, want 4", checked)
	}
}

func TestNoPackageLevelMutableSeams(t *testing.T) {
	// Enforce zero global mutable test seams in production files: only exported
	// sentinel errors (Err*) may be package-level vars.
	fset := token.NewFileSet()
	matches, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatalf("glob: %v", err)
	}
	for _, name := range matches {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, name, nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		for _, decl := range f.Decls {
			gen, ok := decl.(*ast.GenDecl)
			if !ok || gen.Tok != token.VAR {
				continue
			}
			for _, spec := range gen.Specs {
				vs, ok := spec.(*ast.ValueSpec)
				if !ok {
					continue
				}
				for _, ident := range vs.Names {
					if !strings.HasPrefix(ident.Name, "Err") {
						t.Errorf("%s: disallowed package-level var %q (no global mutable test seams)", name, ident.Name)
					}
				}
			}
		}
	}
}

func TestProbeSupportChangesWithFakeDriver(t *testing.T) {
	ctx := context.Background()

	// 1. nil driver -> ErrHardwarePending.
	if err := ProbeSupport(ctx, nil, 42); !errors.Is(err, cuda.ErrHardwarePending) {
		t.Errorf("ProbeSupport(nil) = %v, want cuda.ErrHardwarePending", err)
	}

	// 2. Driver library absent -> ErrHardwarePending.
	absent := newFakeDriver(StateRunning)
	absent.stateErr = &driver.LibraryError{Library: "libcuda.so.1"}
	if err := ProbeSupport(ctx, absent, 42); !errors.Is(err, cuda.ErrHardwarePending) {
		t.Errorf("ProbeSupport(LibraryError) = %v, want cuda.ErrHardwarePending", err)
	}

	// 3. Driver lacks symbol or returns ErrNotSupported -> ErrUnsupported.
	unsupported := newFakeDriver(StateRunning)
	unsupported.stateErr = &driver.CallError{Func: "cuCheckpointProcessGetState", Result: driver.ErrNotSupported}
	if err := ProbeSupport(ctx, unsupported, 42); !errors.Is(err, cuda.ErrUnsupported) {
		t.Errorf("ProbeSupport(ErrNotSupported) = %v, want cuda.ErrUnsupported", err)
	}

	// 4. Healthy fake driver -> nil (proves ProbeSupport is not a constant).
	healthy := newFakeDriver(StateRunning)
	if err := ProbeSupport(ctx, healthy, 42); err != nil {
		t.Errorf("ProbeSupport(healthy) = %v, want nil", err)
	}

	// 5. Invalid PID -> error that does NOT wrap ErrHardwarePending.
	if err := ProbeSupport(ctx, nil, 0); err == nil || errors.Is(err, cuda.ErrHardwarePending) {
		t.Errorf("ProbeSupport(pid=0) = %v, want validation error (not ErrHardwarePending)", err)
	}
}
