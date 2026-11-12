package cuptiowner

import "testing"

func TestModulesProfiled(t *testing.T) {
	const a, b = 0x7001, 0x7002
	if n := ModulesProfiled(a); n != 0 {
		t.Fatalf("ModulesProfiled before any note = %d", n)
	}
	NoteModuleProfiled(a)
	NoteModuleProfiled(a)
	NoteModuleProfiled(b)
	if na, nb := ModulesProfiled(a), ModulesProfiled(b); na != 2 || nb != 1 {
		t.Fatalf("ModulesProfiled = %d, %d; want 2, 1", na, nb)
	}
	if n := ModulesProfiled(0x7003); n != 0 {
		t.Fatalf("ModulesProfiled of an unnoted context = %d", n)
	}
}
