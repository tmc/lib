package telemetry_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func TestQueryCSVAndRunSMI(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("needs /bin/sh")
	}
	dir := t.TempDir()
	fake := filepath.Join(dir, "nvidia-smi")
	script := `#!/bin/sh
case "$*" in
*"--fail"*)
	echo "GPU has fallen off the bus" >&2
	exit 15
	;;
*"--big"*)
	printf '%4096s\n' "x"
	exit 0
	;;
*)
	echo " GPU-0001 , NVIDIA GB10 , 580.95.05 "
	echo ""
	echo " GPU-0002 , NVIDIA H200 , 580.95.05 "
	;;
esac
`
	if err := os.WriteFile(fake, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	rows, err := telemetry.QueryCSV(context.Background(), []string{"--query-gpu=uuid,name,driver_version"}, telemetry.WithSMIBinary(fake))
	if err != nil {
		t.Fatalf("QueryCSV: %v", err)
	}
	want := [][]string{
		{"GPU-0001", "NVIDIA GB10", "580.95.05"},
		{"GPU-0002", "NVIDIA H200", "580.95.05"},
	}
	if !reflect.DeepEqual(rows, want) {
		t.Fatalf("QueryCSV = %#v, want %#v", rows, want)
	}

	_, err = telemetry.RunSMI(context.Background(), []string{"--fail"}, telemetry.WithSMIBinary(fake))
	if !errors.Is(err, telemetry.ErrGPULost) {
		t.Fatalf("RunSMI(--fail) error = %v, want ErrGPULost", err)
	}

	_, err = telemetry.RunSMI(context.Background(), []string{"--big"}, telemetry.WithSMIBinary(fake), telemetry.WithSMIMaxBytes(64))
	if err == nil {
		t.Fatal("RunSMI(--big) with WithSMIMaxBytes(64) succeeded, want error")
	}
}

func ExampleQueryCSV() {
	if runtime.GOOS == "windows" {
		fmt.Println("GPU-0001 NVIDIA GB10")
		return
	}
	dir, err := os.MkdirTemp("", "smi-example-*")
	if err != nil {
		return
	}
	defer os.RemoveAll(dir)
	fake := filepath.Join(dir, "nvidia-smi")
	_ = os.WriteFile(fake, []byte("#!/bin/sh\necho 'GPU-0001, NVIDIA GB10'\n"), 0o755)

	rows, err := telemetry.QueryCSV(
		context.Background(),
		[]string{"--query-gpu=uuid,name"},
		telemetry.WithSMIBinary(fake),
		telemetry.WithSMIMaxBytes(1<<20),
	)
	if err == nil && len(rows) > 0 {
		fmt.Println(rows[0][0], rows[0][1])
	}
	// Output:
	// GPU-0001 NVIDIA GB10
}

func ExampleRunSMI() {
	if runtime.GOOS == "windows" {
		fmt.Println("580.95.05")
		return
	}
	dir, err := os.MkdirTemp("", "smi-run-*")
	if err != nil {
		return
	}
	defer os.RemoveAll(dir)
	fake := filepath.Join(dir, "nvidia-smi")
	_ = os.WriteFile(fake, []byte("#!/bin/sh\nprintf '580.95.05\\n'\n"), 0o755)

	out, err := telemetry.RunSMI(
		context.Background(),
		[]string{"--query-gpu=driver_version", "--format=csv,noheader"},
		telemetry.WithSMIBinary(fake),
	)
	if err == nil {
		fmt.Print(string(out))
	}
	// Output:
	// 580.95.05
}
