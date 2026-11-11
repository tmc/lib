package servesettings

import "testing"

func TestSpecsCopiesTestEnv(t *testing.T) {
	var key string
	for _, s := range Specs() {
		if len(s.TestEnv) > 0 {
			key = s.Key
			s.TestEnv[0] = "CHANGED"
			break
		}
	}
	if key == "" {
		t.Fatal("no spec has TestEnv")
	}
	for _, s := range Specs() {
		if s.Key == key && s.TestEnv[0] == "CHANGED" {
			t.Errorf("changing the TestEnv of a returned %s changed the registry", key)
		}
	}
}
