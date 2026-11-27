//go:build !darwin && !tpu

package qwen35

import (
	"fmt"
	"log"
	"os"

	"github.com/tmc/lib/nvidia/x/cuda"
)

const prefillRegisterRecurrenceDigest = "89340ca19d8eb6eeecef8d9b8b92ae464a9c69f7cdcea83a81d8da917c6902d5"

func (e *Engine) preparePrefillRegisterRecurrence(path string) error {
	image, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read register recurrence cubin: %w", err)
	}
	if err := verifyCooperativePrefill(image, prefillRegisterRecurrenceDigest); err != nil {
		return fmt.Errorf("verify register recurrence cubin: %w", err)
	}
	e.prefillRecurrenceModule, err = cuda.LoadModule(e.dev, image)
	if err != nil {
		return fmt.Errorf("load register recurrence cubin: %w", err)
	}
	e.prefillRegisterRecurrence, err = e.prefillRecurrenceModule.Function("qwen35_gdn_recurrence_norm_prefill_shared")
	if err != nil {
		return fmt.Errorf("find register recurrence entry: %w", err)
	}
	return e.dev.WithContext(func() error {
		residency, err := e.prefillRegisterRecurrence.Raw().MaxActiveBlocksPerMultiprocessor(128, 0)
		if err != nil {
			return fmt.Errorf("query register recurrence occupancy: %w", err)
		}
		if residency < 1 {
			return fmt.Errorf("register recurrence admits no resident CTA")
		}
		log.Printf("qwen35: register recurrence ready, %d CTAs/SM, cubin %s", residency, prefillRegisterRecurrenceDigest)
		return nil
	})
}
