package cuda

import (
	"fmt"
	"reflect"

	"github.com/tmc/lib/nvidia/driver"
)

// SharedPlan describes static and dynamic shared-memory byte requirements
// for a kernel launch, implemented by *cudashared.Plan.
type SharedPlan interface {
	StaticBytes() int64
	DynamicBytes() int64
}

func isNilSharedPlan(plan SharedPlan) bool {
	if plan == nil {
		return true
	}
	rv := reflect.ValueOf(plan)
	return rv.Kind() == reflect.Pointer && rv.IsNil()
}

// HeadroomBudget records measured per-block user and function limits, in bytes.
// Reserved is nil when the optional driver reservation query is unavailable.
// ReservationError retains that query's error. Neither changes Ceiling.
type HeadroomBudget struct {
	UserLimit, CompiledStatic, FunctionDynamic, Ceiling int64
	Reserved                                            *int64
	ReservationError                                    error
}

// InspectHeadroom queries the device and loaded function owned by kernel.
// The caller must keep the module open and serialize configuration changes.
func InspectHeadroom(kernel *Kernel) (HeadroomBudget, error) {
	p, err := kernelHeadroomProbes(kernel)
	if err != nil {
		return HeadroomBudget{}, err
	}
	return inspectHeadroom(p)
}

type headroomProbes struct {
	device   func(driver.DeviceAttribute) (int, error)
	function func(driver.FunctionAttribute) (int, error)
	set      func(driver.FunctionAttribute, int) error
}

func kernelHeadroomProbes(k *Kernel) (headroomProbes, error) {
	dev := k.Device()
	if dev == nil {
		return headroomProbes{}, fmt.Errorf("cudaheadroom: kernel has no device")
	}
	return headroomProbes{dev.Attribute, k.Attribute, k.SetAttribute}, nil
}

func inspectHeadroom(p headroomProbes) (HeadroomBudget, error) {
	if p.device == nil || p.function == nil {
		return HeadroomBudget{}, fmt.Errorf("cudaheadroom: unavailable attribute probes")
	}
	mode, err := p.function(driver.FuncAttributeSharedMemoryMode)
	if err != nil {
		return HeadroomBudget{}, fmt.Errorf("cudaheadroom: query shared mode: %w", err)
	}
	if mode != int(driver.SharedMemoryModeDefault) {
		return HeadroomBudget{}, fmt.Errorf("cudaheadroom: unsupported shared mode %d", mode)
	}
	user, err := p.device(driver.DevAttrMaxSharedMemoryPerBlockOptin)
	if err != nil {
		return HeadroomBudget{}, fmt.Errorf("cudaheadroom: query user limit: %w", err)
	}
	static, err := p.function(driver.FuncAttributeSharedSizeBytes)
	if err != nil {
		return HeadroomBudget{}, fmt.Errorf("cudaheadroom: query compiled static size: %w", err)
	}
	dynamic, err := p.function(driver.FuncAttributeMaxDynamicSharedSizeBytes)
	if err != nil {
		return HeadroomBudget{}, fmt.Errorf("cudaheadroom: query function dynamic limit: %w", err)
	}
	b, err := buildHeadroomBudget(int64(user), int64(static), int64(dynamic))
	if err != nil {
		return HeadroomBudget{}, err
	}
	reserved, err := p.device(driver.DevAttrReservedSharedMemoryPerBlock)
	if err != nil {
		b.ReservationError = err
	} else if reserved < 0 {
		b.ReservationError = fmt.Errorf("cudaheadroom: negative reservation %d", reserved)
	} else {
		v := int64(reserved)
		b.Reserved = &v
	}
	return b, nil
}

func buildHeadroomBudget(user, static, dynamic int64) (HeadroomBudget, error) {
	if user <= 0 || static < 0 || dynamic < 0 || static > user {
		return HeadroomBudget{}, fmt.Errorf("cudaheadroom: invalid measured limits user=%d static=%d dynamic=%d", user, static, dynamic)
	}
	ceiling := user - static
	if dynamic < ceiling {
		ceiling = dynamic
	}
	return HeadroomBudget{UserLimit: user, CompiledStatic: static, FunctionDynamic: dynamic, Ceiling: ceiling}, nil
}

// CheckSharedPlan checks plan against fresh measured limits for kernel.
func CheckSharedPlan(kernel *Kernel, plan SharedPlan, otherStatic int64) (HeadroomBudget, error) {
	p, err := kernelHeadroomProbes(kernel)
	if err != nil {
		return HeadroomBudget{}, err
	}
	return checkMeasuredSharedPlan(p, plan, otherStatic)
}

func checkMeasuredSharedPlan(p headroomProbes, plan SharedPlan, otherStatic int64) (HeadroomBudget, error) {
	b, err := inspectHeadroom(p)
	if err != nil {
		return HeadroomBudget{}, err
	}
	if err := checkSharedPlan(b, plan, otherStatic, true); err != nil {
		return b, err
	}
	return b, nil
}

func checkSharedPlan(b HeadroomBudget, p SharedPlan, other int64, capCeiling bool) error {
	if isNilSharedPlan(p) {
		return fmt.Errorf("cudaheadroom: nil shared plan")
	}
	static, dynamic := p.StaticBytes(), p.DynamicBytes()
	if static < 0 || dynamic < 0 || other < 0 || other > b.CompiledStatic || static != b.CompiledStatic-other {
		return fmt.Errorf("cudaheadroom: static correspondence mismatch plan=%d other=%d compiled=%d", static, other, b.CompiledStatic)
	}
	ceiling := b.UserLimit - b.CompiledStatic
	if capCeiling {
		ceiling = b.Ceiling
	}
	if dynamic > ceiling {
		return fmt.Errorf("cudaheadroom: requested dynamic shared memory %d bytes exceeds ceiling %d bytes", dynamic, ceiling)
	}
	return nil
}

// PrepareSharedPlan validates the device budget and static correspondence, raises the
// function dynamic limit only if needed, and reads it back before checking plan.
func PrepareSharedPlan(kernel *Kernel, plan SharedPlan, otherStatic int64) (HeadroomBudget, error) {
	p, err := kernelHeadroomProbes(kernel)
	if err != nil {
		return HeadroomBudget{}, err
	}
	return prepareSharedPlan(p, plan, otherStatic)
}

func prepareSharedPlan(p headroomProbes, plan SharedPlan, otherStatic int64) (HeadroomBudget, error) {
	b, err := inspectHeadroom(p)
	if err != nil {
		return HeadroomBudget{}, err
	}
	if err = checkSharedPlan(b, plan, otherStatic, false); err != nil {
		return b, err
	}
	need := plan.DynamicBytes()
	if need > b.FunctionDynamic {
		if need > int64(^uint32(0)>>1) {
			return b, fmt.Errorf("cudaheadroom: dynamic size exceeds function attribute range")
		}
		if p.set == nil {
			return b, fmt.Errorf("cudaheadroom: unavailable dynamic limit setter")
		}
		if err = p.set(driver.FuncAttributeMaxDynamicSharedSizeBytes, int(need)); err != nil {
			return b, fmt.Errorf("cudaheadroom: set dynamic limit: %w", err)
		}
	}
	return checkMeasuredSharedPlan(p, plan, otherStatic)
}
