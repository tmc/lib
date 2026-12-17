//go:build linux

package cuptix_test

import (
	"encoding/json"
	"errors"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func TestNativeStallReasons(t *testing.T) {
	d := cudatest.Require(t)
	defer d.Close()

	err := d.WithContext(func() error {
		ctx, err := driver.CtxGetCurrent()
		if err != nil {
			return err
		}
		ctxHandle := ctx
		disable, err := cuptix.Enable(ctxHandle)
		if disable != nil {
			defer func() {
				if disErr := disable(); disErr != nil {
					t.Errorf("disable: %v", disErr)
				}
			}()
		}
		if err != nil {
			return err
		}
		inventory, err := cuptix.StallReasons(ctxHandle, 1024)
		if err != nil {
			return err
		}
		if len(inventory.Reasons) == 0 {
			t.Fatal("expected non-empty stall reason inventory")
		}
		data, err := json.Marshal(inventory)
		if err != nil {
			return err
		}
		t.Logf("native reason inventory (version %d, %d reasons): %s", inventory.CUPTIVersion, len(inventory.Reasons), data)
		return nil
	})
	if errors.Is(err, errors.ErrUnsupported) {
		// Fail closed by default so an unwitnessed CUPTI version on a
		// qualified host does not skip silently. Set
		// CUPTI_PC_ALLOW_UNQUALIFIED=1 on hosts whose CUPTI patch release
		// has not yet been witnessed (e.g. Modal L4 on CUPTI 130501).
		if os.Getenv("CUPTI_PC_ALLOW_UNQUALIFIED") == "1" {
			t.Skipf("installed CUPTI has no qualified stall reason layout: %v", err)
		}
		t.Fatalf("installed CUPTI has no qualified stall reason layout (set CUPTI_PC_ALLOW_UNQUALIFIED=1 to skip): %v", err)
	}
	if err != nil {
		t.Fatal(err)
	}
}
