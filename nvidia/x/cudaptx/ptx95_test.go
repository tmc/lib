package cudaptx

import "testing"

func TestArchitectureCompatibilityTiers(t *testing.T) {
	for _, tc := range []struct {
		target, required string
		want             bool
	}{
		{"sm_121a", "sm_100a", false}, {"sm_120", "sm_120a", false},
		{"sm_121a", "sm_100f", false}, {"sm_121a", "sm_120f", true},
		{"sm_121f", "sm_120f", true}, {"sm_121", "sm_120f", false},
		{"sm_120f", "sm_121f", false}, {"sm_107a", "sm_100f", true},
		{"sm_110a", "sm_100f", false}, {"sm_121a", "sm_121a", true},
		{"sm_121f", "sm_121a", false}, {"sm_121a", "sm_100", true},
		{"sm_89", "sm_100", false}, {"garbage", "garbage", false},
		{"sm_121oops", "sm_100", false}, {"sm_121a", "sm_", false},
	} {
		t.Run(tc.target+"/"+tc.required, func(t *testing.T) {
			if got := architectureCompatible(tc.target, tc.required); got != tc.want {
				t.Errorf("got %v want %v", got, tc.want)
			}
		})
	}
}

func TestMetadataSection(t *testing.T) {
	for _, section := range []string{
		`.metadata_section { .metadata_domain 1 .metadata 1 { .b8 0 .metadata_label "x" } }`,
		".metadata_section\n{\n.metadata_domain 1\n.metadata 1 {\n.metadata_label \"brace } and {\"\n}\n}\n",
		".metadata_section { /* } ignored */ .metadata 1 { .b32 2 } }",
	} {
		text := ".version 9.5\n.target sm_121a\n" + section + " .visible .entry k() { ret; }\n"
		m, err := ParseString(text)
		if err != nil {
			t.Fatal(err)
		}
		if m.Kernel("k") == nil || len(m.Kernel("k").Instructions) != 1 {
			t.Fatalf("lost kernel: %+v", m)
		}
	}
	if _, err := ParseString(".metadata_section { .metadata 1 { .b8 1 }"); err == nil {
		t.Fatal("accepted unterminated metadata")
	}
}

func TestPTX95Inventory(t *testing.T) {
	if PTXISAVersion != "9.5" || PTXISAToolkit != "CUDA 13.5" {
		t.Fatal("wrong ISA version")
	}
	for _, name := range []string{"trace", "trace.mark", ".metadata_section", "%locality_domain_id", "%locality_domain_supplemental_sm", "%perctamemoryoffset", "%perctamemorysize"} {
		doc := LookupDoc(name)
		if doc == nil || doc.Name == "" {
			t.Errorf("missing documentation %q", name)
		}
	}
	if !IsInstructionKeyword("trace") {
		t.Error("trace keyword missing")
	}
	if !IsDirective(".metadata_section") {
		t.Error("metadata directive missing")
	}
	for _, name := range []string{"%locality_domain_id", "%locality_domain_supplemental_sm", "%perctamemoryoffset", "%perctamemorysize"} {
		if !IsSpecialRegister(name) {
			t.Errorf("register %s missing", name)
		}
	}
	if InstructionCategory("trace") != CatMiscellaneous {
		t.Error("trace category")
	}
}

func TestContradictedPTXKeywordsAbsent(t *testing.T) {
	for _, name := range []string{"setctapersm", "memmap"} {
		if IsInstructionKeyword(name) {
			t.Errorf("contradicted instruction %q is registered", name)
		}
		if LookupDoc(name) != nil {
			t.Errorf("contradicted instruction %q has documentation", name)
		}
	}
}

func TestIndexedRegisterNamesNotTruncated(t *testing.T) {
	for _, name := range []string{"%envreg", "%reserved_smem_offset_"} {
		if _, ok := ptxSpecialRegisters[name]; ok {
			t.Errorf("HTML conversion registered truncated name %q", name)
		}
	}
	if !IsSpecialRegister("%envreg31") || !IsSpecialRegister("%reserved_smem_offset_1") {
		t.Fatal("indexed registers lost")
	}
}
