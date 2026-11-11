package cudaoccupancy

// RegisterAllocation describes whether compiled register-allocation metadata
// was present. It neither authenticates its producer nor proves callability.
type RegisterAllocation string

const (
	// RegisterAllocationCallerSupplied preserves the existing struct-literal
	// API: values, including zero, are analytical inputs supplied by the caller.
	RegisterAllocationCallerSupplied RegisterAllocation = ""
	// RegisterAllocationPresent means a supported allocation field was decoded.
	RegisterAllocationPresent RegisterAllocation = "present"
	// RegisterAllocationInvalid means allocation records conflict or cannot be decoded.
	RegisterAllocationInvalid RegisterAllocation = "invalid"
	// RegisterAllocationAbsent means no supported allocation field was decoded.
	RegisterAllocationAbsent RegisterAllocation = "absent"
)

func (p RegisterAllocation) available() bool {
	return p == RegisterAllocationCallerSupplied || p == RegisterAllocationPresent
}

// observeRegisterAllocation preserves the current last-value field while making
// conflicting allocations unavailable. A later record cannot clear a conflict.
func observeRegisterAllocation(state *RegisterAllocation, registers *int, value int) {
	if *state == RegisterAllocationPresent && *registers != value {
		*state = RegisterAllocationInvalid
	}
	*registers = value
	if *state != RegisterAllocationInvalid {
		*state = RegisterAllocationPresent
	}
}
