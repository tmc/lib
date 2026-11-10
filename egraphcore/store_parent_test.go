package egraphcore

import "testing"

func TestStoreParent(t *testing.T) {
	s := NewStore[uint32, int]()
	a, _ := s.Insert("a", func(uint32) int { return 1 })
	b, _ := s.Insert("b", func(uint32) int { return 2 })
	c, _ := s.Insert("c", func(uint32) int { return 3 })
	s.LinkRoots(a, b, b) // a -> b
	s.LinkRoots(b, c, c) // b -> c, so a reaches c through b
	for _, tt := range []struct {
		id, want uint32
		ok       bool
	}{
		{a, b, true}, // not c: Parent neither follows nor compresses
		{b, c, true},
		{c, c, true},
		{3, 3, false},
	} {
		if got, ok := s.Parent(tt.id); got != tt.want || ok != tt.ok {
			t.Errorf("Parent(%d) = %d, %v; want %d, %v", tt.id, got, ok, tt.want, tt.ok)
		}
	}
	if got, _ := s.Parent(a); got != b {
		t.Fatalf("Parent(%d) after a second call = %d, want %d", a, got, b)
	}
	var nilStore *Store[uint32, int]
	if _, ok := nilStore.Parent(0); ok {
		t.Fatal("nil store reported a parent")
	}
}
