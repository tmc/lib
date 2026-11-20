package kernelcheck_test

import (
	"bytes"
	"context"
	"errors"
	"os/exec"
	"reflect"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

// TestCheckStaticScoped pins that the scoped static check, which lists only
// the checked kernel, gives the same result as a check from a listing of the
// whole cubin, for every kernel of multi-kernel cubins.
func TestCheckStaticScoped(t *testing.T) {
	if _, err := exec.LookPath("nvdisasm"); err != nil {
		t.Skip("nvdisasm not in PATH")
	}
	for _, path := range []string{
		"../../../isa/sass/testdata/align/align.cubin.hex",
		"../../../isa/sass/testdata/kernels.cubin.hex",
	} {
		cubin, err := kernelcheck.ReadCubin(path)
		if err != nil {
			t.Fatal(err)
		}
		whole, err := sass.Disassembler{}.Disassemble(context.Background(), cubin, sass.Options{PrintCode: true, PrintHex: true})
		if err != nil {
			t.Fatal(err)
		}
		ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
		if err != nil {
			t.Fatal(err)
		}
		kernels, err := elfinspect.Kernels(ef)
		ef.Close()
		if err != nil {
			t.Fatal(err)
		}
		if len(kernels) < 2 {
			t.Fatalf("%s: want a multi-kernel cubin, have %d kernels", path, len(kernels))
		}
		_, nativeErr := sass.DecodeCUBIN(cubin)
		native := nativeErr == nil
		lc := kernelcheck.DefaultLaunchParams().LaunchContract()
		for _, k := range kernels {
			want, wantErr := kernelcheck.CheckStatic(cubin, string(whole.Stdout), k.Name, lc)
			got, gotErr := kernelcheck.CheckStatic(cubin, "", k.Name, lc)
			if (wantErr == nil) != (gotErr == nil) {
				t.Fatalf("%s %s: whole-listing error %v, scoped error %v", path, k.Name, wantErr, gotErr)
			}
			if wantErr != nil {
				continue
			}
			// With native tables, the whole-listing check compares the listing
			// against a native decode while the scoped check is the native
			// decode, so SASSParity measures different pairs. Without them,
			// both compare a listing with itself and every field must agree.
			if native {
				want.Facts.SASSParity, got.Facts.SASSParity = "", ""
			}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("%s %s: scoped static result differs\nscoped: %+v\nwhole:  %+v", path, k.Name, got, want)
			}
		}
	}
}

// TestCheckStaticOutputBudget checks that a Checker's budget reaches nvdisasm
// and that running out of it names the budget.
func TestCheckStaticOutputBudget(t *testing.T) {
	if _, err := exec.LookPath("nvdisasm"); err != nil {
		t.Skip("nvdisasm not in PATH")
	}
	const path = "../../../isa/sass/testdata/align/align.cubin.hex"
	cubin, err := kernelcheck.ReadCubin(path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := sass.DecodeCUBIN(cubin); err == nil {
		t.Skip("native tables present: nvdisasm is not run")
	}
	c := kernelcheck.Checker{Disassembler: sass.Disassembler{MaxOutputBytes: 1}}
	_, err = c.CheckStatic(cubin, "", "scale4", kernelcheck.DefaultLaunchParams().LaunchContract())
	if !errors.Is(err, sass.ErrOutputLimit) || !strings.Contains(err.Error(), "output budget") {
		t.Fatalf("CheckStatic with a 1-byte budget: error %v, want ErrOutputLimit naming the budget", err)
	}
}
