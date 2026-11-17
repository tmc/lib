package kernel

import "testing"

func TestSpecRegistryValidationAndLookup(t *testing.T) {
	reg := NewSpecRegistry()

	invalid := []struct {
		name string
		spec KernelSpec
	}{
		{"empty_name", KernelSpec{Op: "rmsnorm", Source: func(any) (string, error) { return "", nil }}},
		{"empty_op", KernelSpec{Name: "quant/rmsnorm", Source: func(any) (string, error) { return "", nil }}},
		{"nil_source", KernelSpec{Name: "quant/rmsnorm", Op: "rmsnorm"}},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			if err := reg.Register(tc.spec); err == nil {
				t.Fatalf("Register(%+v) succeeded, want validation error", tc.spec)
			}
		})
	}

	specA := KernelSpec{
		Name:    "quant/rmsnorm_q8_1",
		Op:      "rmsnorm_q8_1",
		Pattern: "(rmsnorm_q8_1 ?x ?w ?eps)",
		Source:  func(any) (string, error) { return "extern \"C\" __global__ void rmsnorm_q8_1() {}", nil },
		Geometry: func(any) (LaunchGeometry, error) {
			return LaunchGeometry{Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{128, 1, 1}}, nil
		},
		Budget: func(any) SpecBudget {
			return SpecBudget{MinSM: 80, MaxRegisters: 64}
		},
		Reference: func(_ any, inputs ...[]float64) ([]float64, error) {
			return inputs[0], nil
		},
	}
	specB := KernelSpec{
		Name: "tile/tcgen05_mma",
		Op:   "tcgen05_mma",
		Source: func(any) (string, error) {
			return ".version 8.8\n.target sm_100a\n.visible .entry tcgen05_mma() { ret; }\n", nil
		},
		Budget: func(any) SpecBudget {
			return SpecBudget{MinSM: 100, ArchFamilyOnly: true}
		},
	}

	if err := reg.Register(specA); err != nil {
		t.Fatalf("Register(specA): %v", err)
	}
	if err := reg.Register(specB); err != nil {
		t.Fatalf("Register(specB): %v", err)
	}
	if err := reg.Register(specA); err == nil {
		t.Fatal("duplicate Register(specA) succeeded, want error")
	}

	got, ok := reg.Lookup("quant/rmsnorm_q8_1")
	if !ok || got.Op != "rmsnorm_q8_1" {
		t.Fatalf("Lookup(quant/rmsnorm_q8_1) = (%+v, %v)", got, ok)
	}
	entry, err := got.EntryName(nil)
	if err != nil || entry != "quant_rmsnorm_q8_1" {
		t.Fatalf("EntryName = (%q, %v), want (quant_rmsnorm_q8_1, nil)", entry, err)
	}

	cands := reg.Candidates("rmsnorm_q8_1")
	if len(cands) != 1 || cands[0].Name != specA.Name {
		t.Fatalf("Candidates(rmsnorm_q8_1) = %+v", cands)
	}
	if got := reg.Candidates("missing"); got != nil {
		t.Fatalf("Candidates(missing) = %+v, want nil", got)
	}
	all := reg.All()
	if len(all) != 2 || all[0].Name != specA.Name || all[1].Name != specB.Name {
		t.Fatalf("All() = %+v, want [%s, %s]", all, specA.Name, specB.Name)
	}

	if !specA.SupportsTarget(nil, "sm_80") || !specA.SupportsTarget(nil, "sm_121a") || specA.SupportsTarget(nil, "sm_75") {
		t.Fatal("specA.SupportsTarget unexpected result")
	}
	if !specB.SupportsTarget(nil, "sm_100a") || specB.SupportsTarget(nil, "sm_100") || specB.SupportsTarget(nil, "sm_90a") {
		t.Fatal("specB.SupportsTarget failed ArchFamilyOnly or MinSM gate")
	}
}
