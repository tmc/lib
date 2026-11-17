package layout

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// ValidatePTX validates all kernel definitions in the given PTX module, reporting
// any pipeline or mbarrier protocol violations.
func ValidatePTX(mod *ptx.Module, opts ...BarrierOption) ([]ValidationError, error) {
	if mod == nil {
		return nil, fmt.Errorf("cudapipeline: nil module")
	}
	tracker := NewBarrierTracker(opts...)
	return tracker.Validate(mod)
}

// ValidateKernel validates a single PTX kernel definition, reporting any pipeline
// or mbarrier protocol violations.
func ValidateKernel(k *ptx.Kernel, opts ...BarrierOption) ([]ValidationError, error) {
	if k == nil {
		return nil, fmt.Errorf("cudapipeline: nil kernel")
	}
	tracker := NewBarrierTracker(opts...)
	return tracker.ValidateKernel(k)
}

// Validate audits all kernel definitions in mod and reports any pipeline or mbarrier
// protocol violations.
func (t *BarrierTracker) Validate(mod *ptx.Module) ([]ValidationError, error) {
	if mod == nil {
		return nil, fmt.Errorf("cudapipeline: nil module")
	}
	if t.targetArch == "" && mod.Target != "" {
		t.targetArch = mod.Target
	}
	var violations []ValidationError
	for _, k := range mod.Kernels {
		if !k.Body {
			continue
		}
		errs, err := t.ValidateKernel(k)
		if err != nil {
			return nil, err
		}
		violations = append(violations, errs...)
	}
	return violations, nil
}

// ValidateKernel audits a single kernel instruction sequence and reports any
// pipeline or mbarrier protocol violations.
func (t *BarrierTracker) ValidateKernel(k *ptx.Kernel) ([]ValidationError, error) {
	if k == nil {
		return nil, fmt.Errorf("cudapipeline: nil kernel")
	}
	t.Reset()
	var violations []ValidationError

	// The parsed instruction list does not retain labels. It cannot prove a
	// branch target or backedge, including the loops produced by EmitWaitLoop.
	// Report those protocols as unsupported rather than trusting label spelling.
	hasBarrierOps := false
	for _, inst := range k.Instructions {
		if protocolOpcode(inst.Opcode) {
			hasBarrierOps = true
			break
		}
	}
	if hasBarrierOps {
		for idx, inst := range k.Instructions {
			op, _, _ := strings.Cut(inst.Opcode, ".")
			switch op {
			case "bra", "brx", "call":
			case "ret", "exit":
				if idx == len(k.Instructions)-1 && inst.Predicate == "" {
					continue
				}
			default:
				continue
			}
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrUnsupportedControlFlow,
				Message:   "instruction-only analysis cannot verify control flow across the barrier protocol",
			})
		}
	}

	for _, inst := range k.Instructions {
		errs := t.processInstruction(inst)
		violations = append(violations, errs...)
	}

	return violations, nil
}

func protocolOpcode(op string) bool {
	return op == "mbarrier" || strings.HasPrefix(op, "mbarrier.") || strings.HasPrefix(op, "cp.async.bulk")
}

// modeledProtocolOpcode lists the exact instruction forms understood by the
// handlers below. It is an analysis subset, not an assembler capability table.
// In particular, the legacy TMEM forms still require their explicit opt-in.
func modeledProtocolOpcode(op string) bool {
	switch op {
	case "mbarrier.init.shared::cta.b64",
		"mbarrier.inval.shared::cta.b64",
		"mbarrier.arrive.expect_tx.shared::cta.b64",
		"mbarrier.expect_tx.shared::cta.b64",
		"mbarrier.arrive.shared::cta.b64",
		"mbarrier.complete_tx.shared::cta.b64",
		"mbarrier.try_wait.parity.shared::cta.b64",
		"mbarrier.test_wait.parity.shared::cta.b64",
		"mbarrier.try_wait.shared::cta.b64",
		"mbarrier.test_wait.shared::cta.b64",
		"cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes",
		"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes",
		"cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes",
		"cp.async.bulk.tensor.2d.tmem.global.mbarrier::complete_tx::bytes",
		"cp.async.bulk.tmem.global.mbarrier::complete_tx::bytes":
		return true
	}
	return false
}

func (t *BarrierTracker) processInstruction(inst ptx.Instruction) []ValidationError {
	if protocolOpcode(inst.Opcode) && (!modeledProtocolOpcode(inst.Opcode) || inst.Predicate != "") {
		return []ValidationError{{
			Line:      inst.Line,
			Opcode:    inst.Opcode,
			Violation: "unsupported pipeline instruction",
			Message:   "instruction form or predicate is outside the modeled barrier protocol",
		}}
	}
	var violations []ValidationError
	operands := ptx.SplitOperands(inst.Operands)
	// Read a numeric move source before invalidating destinations, including
	// when the source and destination are the same register.
	var moveValue int64
	var moveKnown bool
	if strings.HasPrefix(inst.Opcode, "mov.") && len(operands) >= 2 && inst.Predicate == "" {
		moveValue, moveKnown = t.resolveInt(cleanAddress(operands[1]))
	}

	// Forget each possible destination before the value handlers below.
	// Compound destinations do not have modeled scalar value semantics.
	dst := ""
	if len(operands) > 0 {
		destinations := strings.FieldsFunc(operands[0], func(r rune) bool {
			return strings.ContainsRune("{}()|, \t", r)
		})
		for _, destination := range destinations {
			if strings.HasPrefix(destination, "%") {
				delete(t.regs, destination)
				delete(t.regSyms, destination)
			}
		}
		if len(destinations) == 1 && destinations[0] == operands[0] && strings.HasPrefix(operands[0], "%") {
			dst = operands[0]
		}
	}

	// Track values only for unconditional scalar destinations.
	if strings.HasPrefix(inst.Opcode, "mov.") && len(operands) >= 2 {
		if dst == "" || inst.Predicate != "" {
			return nil
		}
		src := cleanAddress(operands[1])
		// A numeric register copy takes its source value now. Retaining only
		// its spelling would either lose this fact or follow a later write.
		if moveKnown {
			t.regs[dst] = moveValue
		} else {
			t.regSyms[dst] = src
		}
		return nil
	}

	if strings.HasPrefix(inst.Opcode, "ld.param.") && len(operands) >= 2 {
		if dst == "" || inst.Predicate != "" {
			return nil
		}
		t.regSyms[dst] = cleanAddress(operands[1])
		return nil
	}

	// tcgen05 instructions validation against target architecture
	if strings.HasPrefix(inst.Opcode, "tcgen05.") {
		if t.targetArch != "" {
			arch, err := ArchProfileFor(t.targetArch)
			if err == nil && !arch.SupportsTCGen05 {
				violations = append(violations, ValidationError{
					Line:      inst.Line,
					Opcode:    inst.Opcode,
					Violation: ErrUnsupportedTMEM,
					Message:   fmt.Sprintf("architecture %s does not support tcgen05/TMEM instructions", t.targetArch),
				})
			}
		}
	}

	// tcgen05.alloc
	if strings.HasPrefix(inst.Opcode, "tcgen05.alloc") {
		if len(operands) >= 2 {
			if cols, ok := t.resolveInt(operands[1]); ok {
				if cols < 32 || cols > 512 || cols%32 != 0 {
					violations = append(violations, ValidationError{
						Line:      inst.Line,
						Opcode:    inst.Opcode,
						Violation: ErrInvalidTMEMColumns,
						Actual:    cols,
						Message:   fmt.Sprintf("tcgen05.alloc column count %d must be in [32, 512] and a multiple of 32", cols),
					})
				}
				t.tmemAllocatedCols += int(cols)
				if t.tmemAllocatedCols > BlackwellTMEMColumns {
					violations = append(violations, ValidationError{
						Line:      inst.Line,
						Opcode:    inst.Opcode,
						Violation: ErrTMEMCapacityExceeded,
						Expected:  int64(BlackwellTMEMColumns),
						Actual:    int64(t.tmemAllocatedCols),
						Message:   fmt.Sprintf("total allocated TMEM columns %d exceeds SM limit of %d", t.tmemAllocatedCols, BlackwellTMEMColumns),
					})
				}
			}
		}
		return violations
	}

	// tcgen05.dealloc
	if strings.HasPrefix(inst.Opcode, "tcgen05.dealloc") {
		if len(operands) >= 2 {
			if cols, ok := t.resolveInt(operands[1]); ok {
				t.tmemAllocatedCols -= int(cols)
				if t.tmemAllocatedCols < 0 {
					t.tmemAllocatedCols = 0
				}
			}
		}
		return violations
	}

	// 1. mbarrier.init
	if strings.HasPrefix(inst.Opcode, "mbarrier.init") {
		if len(operands) < 1 {
			return []ValidationError{{Line: inst.Line, Opcode: inst.Opcode,
				Violation: "unverified barrier arrival count",
				Message:   "barrier initialization has no address or arrival count"}}
		}
		addr := t.resolveSymbol(cleanAddress(operands[0]))
		var count int64
		var known bool
		if len(operands) >= 2 {
			count, known = t.resolveInt(operands[1])
		} else if defaultCount, ok := t.barrierArrivals[addr]; ok {
			count, known = int64(defaultCount), true
		}

		b, exists := t.barriers[addr]
		if exists && b.Initialized && !b.Invalidated {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrDuplicateInit,
				Barrier:   addr,
				Phase:     b.Phase,
				Message:   fmt.Sprintf("barrier %q already initialized at line %d", addr, b.InitLine),
			})
		}

		b = t.getOrCreateBarrier(addr)
		// Refuse an unresolved or invalid initialization rather than inventing
		// one arrival. Subsequent uses remain uninitialized, including after
		// an earlier valid init, so no wait can manufacture a verified phase.
		b.Initialized = false
		b.Invalidated = false
		b.InitLine = inst.Line
		b.ExpectedArrivals = 0
		b.PendingArrivals = 0
		b.Phase = 0
		b.resetTransactions()
		if !known || count <= 0 || uint64(count) > uint64(^uint(0)>>1) {
			kind := "unverified barrier arrival count"
			message := "arrival count cannot be resolved; barrier initialization remains unverified"
			if known {
				kind = "invalid barrier arrival count"
				message = "arrival count must be positive and representable by the barrier model"
			}
			violations = append(violations, ValidationError{
				Line: inst.Line, Opcode: inst.Opcode, Violation: kind,
				Barrier: addr, Actual: count, Message: message,
			})
			return violations
		}
		b.Initialized = true
		b.ExpectedArrivals = int(count)
		b.PendingArrivals = int(count)
		b.Events = append(b.Events, BarrierEvent{
			Line:   inst.Line,
			Opcode: inst.Opcode,
			Kind:   BarrierEventInit,
			Phase:  0,
			Count:  int(count),
		})
		return violations
	}

	// 2. mbarrier.inval
	if strings.HasPrefix(inst.Opcode, "mbarrier.inval") {
		if len(operands) < 1 {
			return nil
		}
		addr := t.resolveSymbol(cleanAddress(operands[0]))
		b := t.Barrier(addr)
		if b == nil || !b.Initialized || b.Invalidated {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrUninitializedBarrier,
				Barrier:   addr,
				Message:   fmt.Sprintf("barrier %q invalidated or uninitialized before mbarrier.inval", addr),
			})
			return violations
		}
		b.Invalidated = true
		b.Events = append(b.Events, BarrierEvent{
			Line:   inst.Line,
			Opcode: inst.Opcode,
			Kind:   BarrierEventInval,
			Phase:  b.Phase,
		})
		return violations
	}

	// 3. mbarrier.arrive.expect_tx
	if strings.HasPrefix(inst.Opcode, "mbarrier.arrive.expect_tx") {
		if len(operands) < 3 {
			return nil
		}
		addr := t.resolveSymbol(cleanAddress(operands[1]))
		b := t.Barrier(addr)
		if b == nil || !b.Initialized {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrUninitializedBarrier,
				Barrier:   addr,
				Message:   fmt.Sprintf("barrier %q used before mbarrier.init", addr),
			})
			return violations
		}
		if b.Invalidated {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrInvalidatedBarrier,
				Barrier:   addr,
				Phase:     b.Phase,
				Message:   fmt.Sprintf("barrier %q was invalidated by mbarrier.inval", addr),
			})
			return violations
		}

		txBytes, known := t.resolveInt(operands[2])
		if err := addTransactionBytes(&b.ExpectedTxBytes, &b.ExpectedTxBytesUnknown, txBytes, known); err != nil {
			violations = append(violations, invalidTransactionBytes(inst, b, err))
		}
		b.HasExpectedTx = true
		b.Arrived = true
		if b.PendingArrivals > 0 {
			b.PendingArrivals--
		}
		b.Events = append(b.Events, BarrierEvent{
			Line:         inst.Line,
			Opcode:       inst.Opcode,
			Kind:         BarrierEventExpectTx,
			Phase:        b.Phase,
			Bytes:        txBytes,
			BytesUnknown: !known,
			Count:        1,
		})
		return violations
	}

	// 4. mbarrier.expect_tx (standalone)
	if strings.HasPrefix(inst.Opcode, "mbarrier.expect_tx") {
		if len(operands) < 2 {
			return nil
		}
		addr := t.resolveSymbol(cleanAddress(operands[0]))
		b := t.Barrier(addr)
		if b == nil || !b.Initialized {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrUninitializedBarrier,
				Barrier:   addr,
				Message:   fmt.Sprintf("barrier %q used before mbarrier.init", addr),
			})
			return violations
		}
		if b.Invalidated {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrInvalidatedBarrier,
				Barrier:   addr,
				Phase:     b.Phase,
				Message:   fmt.Sprintf("barrier %q was invalidated by mbarrier.inval", addr),
			})
			return violations
		}

		txBytes, known := t.resolveInt(operands[1])
		if err := addTransactionBytes(&b.ExpectedTxBytes, &b.ExpectedTxBytesUnknown, txBytes, known); err != nil {
			violations = append(violations, invalidTransactionBytes(inst, b, err))
		}
		b.HasExpectedTx = true
		b.Events = append(b.Events, BarrierEvent{
			Line:         inst.Line,
			Opcode:       inst.Opcode,
			Kind:         BarrierEventExpectTx,
			Phase:        b.Phase,
			Bytes:        txBytes,
			BytesUnknown: !known,
		})
		return violations
	}

	// 5. mbarrier.arrive (without expect_tx)
	if strings.HasPrefix(inst.Opcode, "mbarrier.arrive") && !strings.Contains(inst.Opcode, "expect_tx") {
		if len(operands) < 2 {
			return nil
		}
		addr := t.resolveSymbol(cleanAddress(operands[1]))
		b := t.Barrier(addr)
		if b == nil || !b.Initialized {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrUninitializedBarrier,
				Barrier:   addr,
				Message:   fmt.Sprintf("barrier %q used before mbarrier.init", addr),
			})
			return violations
		}
		if b.Invalidated {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrInvalidatedBarrier,
				Barrier:   addr,
				Phase:     b.Phase,
				Message:   fmt.Sprintf("barrier %q was invalidated by mbarrier.inval", addr),
			})
			return violations
		}

		count := int64(1)
		if len(operands) >= 3 {
			if c, ok := t.resolveInt(operands[2]); ok && c > 0 {
				count = c
			}
		}
		b.Arrived = true
		b.PendingArrivals -= int(count)
		if b.PendingArrivals < 0 {
			b.PendingArrivals = 0
		}
		b.Events = append(b.Events, BarrierEvent{
			Line:   inst.Line,
			Opcode: inst.Opcode,
			Kind:   BarrierEventArrive,
			Phase:  b.Phase,
			Count:  int(count),
		})
		return violations
	}

	// 6. mbarrier.complete_tx
	if strings.HasPrefix(inst.Opcode, "mbarrier.complete_tx") {
		if len(operands) < 2 {
			return nil
		}
		addr := t.resolveSymbol(cleanAddress(operands[0]))
		b := t.Barrier(addr)
		if b == nil || !b.Initialized {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrUninitializedBarrier,
				Barrier:   addr,
				Message:   fmt.Sprintf("barrier %q used before mbarrier.init", addr),
			})
			return violations
		}
		if b.Invalidated {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrInvalidatedBarrier,
				Barrier:   addr,
				Phase:     b.Phase,
				Message:   fmt.Sprintf("barrier %q was invalidated by mbarrier.inval", addr),
			})
			return violations
		}

		txBytes, known := t.resolveInt(operands[1])
		if err := addTransactionBytes(&b.CompletedTxBytes, &b.CompletedTxBytesUnknown, txBytes, known); err != nil {
			violations = append(violations, invalidTransactionBytes(inst, b, err))
		}
		b.Events = append(b.Events, BarrierEvent{
			Line:         inst.Line,
			Opcode:       inst.Opcode,
			Kind:         BarrierEventCopy,
			Phase:        b.Phase,
			Bytes:        txBytes,
			BytesUnknown: !known,
		})
		return violations
	}

	// 7. cp.async.bulk.tensor
	if strings.HasPrefix(inst.Opcode, "cp.async.bulk.tensor") {
		// Audit and reject invalid/unverified bulk TMEM forms like cp.async.bulk.tensor.*.tmem.global
		if !t.allowLegacyTMEM && (strings.Contains(inst.Opcode, ".tmem.") || strings.Contains(inst.Opcode, ".tmem")) {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrInvalidBulkTMEMPTX,
				Message:   fmt.Sprintf("invalid bulk tensor copy targeting TMEM directly: %s (direct global-to-TMEM transfer is unverified/unsupported; requires staged global-to-shared transfer)", inst.Opcode),
			})
		}
		if !strings.Contains(inst.Opcode, "mbarrier::complete_tx::bytes") || len(operands) < 3 {
			return violations
		}
		addr := t.resolveSymbol(cleanAddress(operands[2]))
		b := t.Barrier(addr)
		if b == nil || !b.Initialized {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrUninitializedBarrier,
				Barrier:   addr,
				Message:   fmt.Sprintf("barrier %q used before mbarrier.init", addr),
			})
			return violations
		}
		if b.Invalidated {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrInvalidatedBarrier,
				Barrier:   addr,
				Phase:     b.Phase,
				Message:   fmt.Sprintf("barrier %q was invalidated by mbarrier.inval", addr),
			})
			return violations
		}

		if !b.HasExpectedTx && b.ExpectedTxBytes == 0 {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrUnexpectedTx,
				Barrier:   addr,
				Phase:     b.Phase,
				Message:   fmt.Sprintf("asynchronous tensor copy signaled barrier %q with 0 expected transaction bytes", addr),
			})
		}

		tmap := extractTensorMap(operands[1])
		size, hasSize := t.getTensorSize(tmap)
		if err := addTransactionBytes(&b.CompletedTxBytes, &b.CompletedTxBytesUnknown, size, hasSize); err != nil {
			violations = append(violations, invalidTransactionBytes(inst, b, err))
		}
		b.CopyCount++
		b.Events = append(b.Events, BarrierEvent{
			Line:         inst.Line,
			Opcode:       inst.Opcode,
			Kind:         BarrierEventCopy,
			Phase:        b.Phase,
			Bytes:        size,
			BytesUnknown: !hasSize,
		})
		return violations
	}

	// 8. cp.async.bulk (non-tensor bulk)
	if strings.HasPrefix(inst.Opcode, "cp.async.bulk.") && !strings.HasPrefix(inst.Opcode, "cp.async.bulk.tensor") {
		// Audit and reject invalid/unverified bulk TMEM forms like cp.async.bulk.tmem.global
		if !t.allowLegacyTMEM && (strings.Contains(inst.Opcode, ".tmem.") || strings.Contains(inst.Opcode, ".tmem")) {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrInvalidBulkTMEMPTX,
				Message:   fmt.Sprintf("invalid bulk copy targeting TMEM directly: %s (direct global-to-TMEM transfer is unverified/unsupported; requires staged global-to-shared transfer)", inst.Opcode),
			})
		}
		if !strings.Contains(inst.Opcode, "mbarrier::complete_tx::bytes") || len(operands) < 4 {
			return violations
		}
		addr := t.resolveSymbol(cleanAddress(operands[3]))
		b := t.Barrier(addr)
		if b == nil || !b.Initialized {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrUninitializedBarrier,
				Barrier:   addr,
				Message:   fmt.Sprintf("barrier %q used before mbarrier.init", addr),
			})
			return violations
		}
		if b.Invalidated {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrInvalidatedBarrier,
				Barrier:   addr,
				Phase:     b.Phase,
				Message:   fmt.Sprintf("barrier %q was invalidated by mbarrier.inval", addr),
			})
			return violations
		}

		if !b.HasExpectedTx && b.ExpectedTxBytes == 0 {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrUnexpectedTx,
				Barrier:   addr,
				Phase:     b.Phase,
				Message:   fmt.Sprintf("asynchronous bulk copy signaled barrier %q with 0 expected transaction bytes", addr),
			})
		}

		size, known := t.resolveInt(operands[2])
		if err := addTransactionBytes(&b.CompletedTxBytes, &b.CompletedTxBytesUnknown, size, known); err != nil {
			violations = append(violations, invalidTransactionBytes(inst, b, err))
		}
		b.CopyCount++
		b.Events = append(b.Events, BarrierEvent{
			Line:         inst.Line,
			Opcode:       inst.Opcode,
			Kind:         BarrierEventCopy,
			Phase:        b.Phase,
			Bytes:        size,
			BytesUnknown: !known,
		})
		return violations
	}

	// 9. mbarrier.try_wait.parity and mbarrier.test_wait.parity
	isParityWait := strings.HasPrefix(inst.Opcode, "mbarrier.try_wait.parity") || strings.HasPrefix(inst.Opcode, "mbarrier.test_wait.parity")
	isGenericWait := (strings.HasPrefix(inst.Opcode, "mbarrier.try_wait") || strings.HasPrefix(inst.Opcode, "mbarrier.test_wait")) && !isParityWait

	if isParityWait {
		if len(operands) < 3 {
			return nil
		}
		addr := t.resolveSymbol(cleanAddress(operands[1]))
		b := t.Barrier(addr)
		if b == nil || !b.Initialized {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrUninitializedBarrier,
				Barrier:   addr,
				Message:   fmt.Sprintf("barrier %q used before mbarrier.init", addr),
			})
			return violations
		}
		if b.Invalidated {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrInvalidatedBarrier,
				Barrier:   addr,
				Phase:     b.Phase,
				Message:   fmt.Sprintf("barrier %q was invalidated by mbarrier.inval", addr),
			})
			return violations
		}

		parity, ok := t.resolveInt(operands[2])
		if !ok {
			return []ValidationError{{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: "unverified wait parity",
				Barrier:   addr,
				Phase:     b.Phase,
				Message:   "wait parity cannot be resolved; barrier phase remains unverified",
			}}
		}
		if parity != 0 && parity != 1 {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrInvalidParity,
				Barrier:   addr,
				Phase:     b.Phase,
				Actual:    parity,
				Message:   fmt.Sprintf("invalid phase parity value %d (must be 0 or 1)", parity),
			})
		} else if parity != int64(b.Parity()) {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrPhaseParity,
				Barrier:   addr,
				Phase:     b.Phase,
				Expected:  int64(b.Parity()),
				Actual:    parity,
				Message:   fmt.Sprintf("phase parity mismatch on %q: expected parity %d for phase %d, got %d", addr, b.Parity(), b.Phase, parity),
			})
		}

		if !b.Arrived || b.PendingArrivals > 0 {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrMissingArrive,
				Barrier:   addr,
				Phase:     b.Phase,
				Expected:  int64(b.ExpectedArrivals),
				Actual:    int64(b.ExpectedArrivals - b.PendingArrivals),
				Message:   fmt.Sprintf("barrier %q waited on without prior arrival for phase %d", addr, b.Phase),
			})
		}

		violations = append(violations, transactionBalance(inst, b)...)

		b.Events = append(b.Events, BarrierEvent{
			Line:   inst.Line,
			Opcode: inst.Opcode,
			Kind:   BarrierEventWait,
			Phase:  b.Phase,
			Parity: int(parity),
		})
		b.Phase++
		b.PendingArrivals = b.ExpectedArrivals
		b.resetTransactions()
		return violations
	}

	// 10. mbarrier.try_wait and mbarrier.test_wait (without parity)
	if isGenericWait {
		if len(operands) < 3 {
			return nil
		}
		addr := t.resolveSymbol(cleanAddress(operands[1]))
		b := t.Barrier(addr)
		if b == nil || !b.Initialized {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrUninitializedBarrier,
				Barrier:   addr,
				Message:   fmt.Sprintf("barrier %q used before mbarrier.init", addr),
			})
			return violations
		}
		if b.Invalidated {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrInvalidatedBarrier,
				Barrier:   addr,
				Phase:     b.Phase,
				Message:   fmt.Sprintf("barrier %q was invalidated by mbarrier.inval", addr),
			})
			return violations
		}

		if !b.Arrived || b.PendingArrivals > 0 {
			violations = append(violations, ValidationError{
				Line:      inst.Line,
				Opcode:    inst.Opcode,
				Violation: ErrMissingArrive,
				Barrier:   addr,
				Phase:     b.Phase,
				Expected:  int64(b.ExpectedArrivals),
				Actual:    int64(b.ExpectedArrivals - b.PendingArrivals),
				Message:   fmt.Sprintf("barrier %q waited on without prior arrival for phase %d", addr, b.Phase),
			})
		}

		violations = append(violations, transactionBalance(inst, b)...)

		b.Events = append(b.Events, BarrierEvent{
			Line:   inst.Line,
			Opcode: inst.Opcode,
			Kind:   BarrierEventWait,
			Phase:  b.Phase,
		})
		b.Phase++
		b.PendingArrivals = b.ExpectedArrivals
		b.resetTransactions()
		return violations
	}

	return nil
}

// addTransactionBytes retains the sum of resolved valid sizes, but never
// treats an unresolved or unrepresentable contribution as a known zero.
func addTransactionBytes(total *int64, unknown *bool, bytes int64, known bool) error {
	if !known {
		*unknown = true
		return nil
	}
	if bytes < 0 {
		*unknown = true
		return fmt.Errorf("negative transaction byte size %d", bytes)
	}
	if bytes > math.MaxInt64-*total {
		*unknown = true
		return fmt.Errorf("transaction byte total overflows int64")
	}
	*total += bytes
	return nil
}

func invalidTransactionBytes(inst ptx.Instruction, b *BarrierState, err error) ValidationError {
	return ValidationError{
		Line: inst.Line, Opcode: inst.Opcode, Barrier: b.Name, Phase: b.Phase,
		Violation: ErrInvalidTxBytes, Message: err.Error(),
	}
}

func transactionBalance(inst ptx.Instruction, b *BarrierState) []ValidationError {
	if b.ExpectedTxBytesUnknown || b.CompletedTxBytesUnknown {
		return []ValidationError{{
			Line: inst.Line, Opcode: inst.Opcode, Barrier: b.Name, Phase: b.Phase,
			Violation: ErrUnverifiedTxBytes,
			Message: fmt.Sprintf("transaction byte balance cannot be verified: expected total unknown=%t, completed total unknown=%t; known subtotals %d and %d",
				b.ExpectedTxBytesUnknown, b.CompletedTxBytesUnknown, b.ExpectedTxBytes, b.CompletedTxBytes),
		}}
	}
	if !b.HasExpectedTx || b.ExpectedTxBytes == b.CompletedTxBytes {
		return nil
	}
	message := fmt.Sprintf("transaction byte count mismatch on %q: expected %d bytes, completed %d bytes", b.Name, b.ExpectedTxBytes, b.CompletedTxBytes)
	if b.CopyCount == 0 && b.CompletedTxBytes == 0 {
		message = fmt.Sprintf("transaction byte count mismatch on %q: expected %d bytes, 0 copy operations issued", b.Name, b.ExpectedTxBytes)
	}
	return []ValidationError{{
		Line: inst.Line, Opcode: inst.Opcode, Barrier: b.Name, Phase: b.Phase,
		Violation: ErrMismatchedTxBytes, Expected: b.ExpectedTxBytes, Actual: b.CompletedTxBytes, Message: message,
	}}
}

func (t *BarrierTracker) resolveInt(valStr string) (int64, bool) {
	valStr = strings.TrimSpace(valStr)
	if val, err := strconv.ParseInt(valStr, 0, 64); err == nil {
		return val, true
	}
	if v, ok := t.regs[valStr]; ok {
		return v, true
	}
	return 0, false
}

func cleanAddress(op string) string {
	op = strings.TrimSpace(op)
	if strings.HasPrefix(op, "[") && strings.HasSuffix(op, "]") {
		op = strings.TrimSpace(op[1 : len(op)-1])
	}
	return strings.Join(strings.Fields(op), "")
}

func extractTensorMap(op string) string {
	op = strings.TrimSpace(op)
	if strings.HasPrefix(op, "[") && strings.HasSuffix(op, "]") {
		op = strings.TrimSpace(op[1 : len(op)-1])
	}
	if i := strings.Index(op, ","); i >= 0 {
		op = op[:i]
	}
	return strings.TrimSpace(op)
}
