package cuptipcsampling

import (
	"errors"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
)

// A testBatch is one answer to a read: one PC record of five samples if pc
// is set, and otherwise total samples, nonUser of them not of the user.
type testBatch struct {
	pc             bool
	total, nonUser uint64
}

// testBatches returns a query that answers successive reads with batches.
func testBatches(batches ...testBatch) func(*cupti.PCSamplingGetDataParams) error {
	var mu sync.Mutex
	return func(p *cupti.PCSamplingGetDataParams) error {
		mu.Lock()
		defer mu.Unlock()
		if len(batches) == 0 {
			return nil
		}
		b := batches[0]
		batches = batches[1:]
		if b.pc {
			return testPublicOnePC(p)
		}
		d := (*cupti.PCSamplingData)(nativePointer(p.PcSamplingData))
		d.TotalSamples, d.NonUsrKernelsTotalSamples = b.total, b.nonUser
		return nil
	}
}

// TestSessionCloseUnattributed checks the guard at the level every reader
// shares: a session read directly, with no phase around it, fails at Close
// when its batches hold samples and no PC record.
func TestSessionCloseUnattributed(t *testing.T) {
	for _, tt := range []struct {
		name                        string
		batches                     []testBatch
		reads                       int
		samples, nonUser, pcRecords uint64
		unattributed                bool
	}{
		{"all non-user", []testBatch{{total: 297527, nonUser: 297527}}, 1, 297527, 297527, 0, true},
		{"two reads, all non-user", []testBatch{{total: 4, nonUser: 4}, {total: 6, nonUser: 6}}, 2, 10, 10, 0, true},
		{"samples, none marked non-user", []testBatch{{total: 12}}, 1, 12, 0, 0, true},
		{"no samples", nil, 2, 0, 0, 0, false},
		{"never read", []testBatch{{total: 9, nonUser: 9}}, 0, 0, 0, 0, false},
		{"PC then non-user", []testBatch{{pc: true}, {total: 9, nonUser: 9}}, 2, 14, 9, 1, false},
		{"non-user then PC", []testBatch{{total: 9, nonUser: 9}, {pc: true}}, 2, 14, 9, 1, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			api := testPublicControlAPI()
			api.driver = func() (int, error) { return 13050, nil }
			s, err := startSession(5, testPublicConfig(), api, testPublicInventory, testPublicNames, testBatches(tt.batches...))
			if err != nil {
				t.Fatal(err)
			}
			for i := 0; i < tt.reads; i++ {
				if _, err := s.Read(); err != nil {
					t.Fatalf("Read %d: %v", i, err)
				}
			}
			if err := s.Stop(); err != nil {
				t.Fatal(err)
			}
			err = s.Close()
			if errors.Is(err, ErrNoUserPCs) != tt.unattributed || (err != nil) != tt.unattributed {
				t.Fatalf("Close = %v, want unattributed %v", err, tt.unattributed)
			}
			info := s.Info()
			if info.TotalSamples != tt.samples || info.NonUserSamples != tt.nonUser || info.PCRecords != tt.pcRecords {
				t.Errorf("Info totals = %d samples, %d non-user, %d PC records; want %d, %d, %d",
					info.TotalSamples, info.NonUserSamples, info.PCRecords, tt.samples, tt.nonUser, tt.pcRecords)
			}
			if !info.Closed {
				t.Error("session left open")
			}
			if tt.unattributed {
				for _, want := range []string{"CUPTI 130001 on CUDA driver 13050", "libnvperf_host ", "the known cause is a module loaded while", "module-profiled callback", "or launched under it before sampling was first enabled", "load modules before enabling it"} {
					if !strings.Contains(err.Error(), want) {
						t.Errorf("error %q does not contain %q", err, want)
					}
				}
			}
			// The verdict is the session's: a second Close repeats it.
			if again := s.Close(); errors.Is(again, ErrNoUserPCs) != tt.unattributed {
				t.Errorf("second Close = %v, want unattributed %v", again, tt.unattributed)
			}
		})
	}
}

// TestSessionCloseUnattributedHandoff checks that batches delivered through
// the ring to a concurrent consumer are counted too.
func TestSessionCloseUnattributedHandoff(t *testing.T) {
	for _, tt := range []struct {
		name         string
		batches      []testBatch
		samples      uint64
		unattributed bool
	}{
		{"all non-user", []testBatch{{total: 7, nonUser: 7}, {total: 8, nonUser: 8}}, 15, true},
		{"one PC", []testBatch{{total: 7, nonUser: 7}, {pc: true}}, 12, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := testPublicConfig()
			cfg.BufferCount, cfg.MaxOutputBytes, cfg.MaxReads, cfg.MaxNames = 3, 608, 10, 10
			s, err := startSession(5, cfg, testPublicControlAPI(), testPublicInventory, testPublicNames, testBatches(tt.batches...))
			if err != nil {
				t.Fatal(err)
			}
			var got int
			stop, err := s.DrainConcurrent(func(Batch) error { got++; return nil })
			if err != nil {
				t.Fatal(err)
			}
			for range tt.batches {
				if err := s.Handoff(); err != nil {
					t.Fatal(err)
				}
			}
			if err := stop(); err != nil {
				t.Fatal(err)
			}
			if got != len(tt.batches) {
				t.Fatalf("consumer saw %d batches, want %d", got, len(tt.batches))
			}
			err = s.Close()
			if errors.Is(err, ErrNoUserPCs) != tt.unattributed || (err != nil) != tt.unattributed {
				t.Fatalf("Close = %v, want unattributed %v", err, tt.unattributed)
			}
			if info := s.Info(); info.TotalSamples != tt.samples {
				t.Errorf("Info.TotalSamples = %d, want %d", info.TotalSamples, tt.samples)
			}
		})
	}
}

// TestSessionCloseUnattributedFinalBatch checks that the batch CUPTI leaves
// in the configured buffer at disable is counted with the rest.
func TestSessionCloseUnattributedFinalBatch(t *testing.T) {
	for _, tt := range []struct {
		name         string
		batches      []testBatch
		finalPC      bool
		samples      uint64
		unattributed bool
	}{
		{"final batch all non-user", nil, false, 9, true},
		{"read and final batch all non-user", []testBatch{{total: 4, nonUser: 4}}, false, 13, true},
		{"PC only in the final batch", []testBatch{{total: 4, nonUser: 4}}, true, 9, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s, err := startSession(5, testPublicConfig(), testPublicControlAPI(), testPublicInventory, testPublicNames, testBatches(tt.batches...))
			if err != nil {
				t.Fatal(err)
			}
			for i := range tt.batches {
				if _, err := s.Read(); err != nil {
					t.Fatalf("Read %d: %v", i, err)
				}
			}
			s.core.control.api.disable = func(*cupti.PCSamplingDisableParams) error {
				out := s.core.control.config.output
				if tt.finalPC {
					out.data.TotalNumPcs, out.data.TotalSamples = 1, 5
					out.pcs[0].FunctionName = 22
					return nil
				}
				out.data.TotalSamples, out.data.NonUsrKernelsTotalSamples = 9, 9
				return nil
			}
			err = s.Close()
			if errors.Is(err, ErrNoUserPCs) != tt.unattributed || (err != nil) != tt.unattributed {
				t.Fatalf("Close = %v, want unattributed %v", err, tt.unattributed)
			}
			if final, ok := s.Final(); !ok || !final.Valid {
				t.Fatalf("Final = %+v, %v", final, ok)
			}
			if info := s.Info(); info.TotalSamples != tt.samples {
				t.Errorf("Info.TotalSamples = %d, want %d", info.TotalSamples, tt.samples)
			}
		})
	}
}

// TestSessionInvalidBatchNotCounted checks that a batch that fails
// validation adds nothing to the totals: its failure is the error, and its
// counts are not evidence of what was attributed.
func TestSessionInvalidBatchNotCounted(t *testing.T) {
	query := func(p *cupti.PCSamplingGetDataParams) error {
		d := (*cupti.PCSamplingData)(nativePointer(p.PcSamplingData))
		d.TotalSamples, d.NonUsrKernelsTotalSamples = 9, 9
		d.HardwareBufferFull = 2 // not a value CUPTI defines
		return nil
	}
	s, err := startSession(5, testPublicConfig(), testPublicControlAPI(), testPublicInventory, testPublicNames, query)
	if err != nil {
		t.Fatal(err)
	}
	if b, err := s.Read(); err == nil || b.Valid {
		t.Fatalf("Read = %+v, %v; want an invalid batch", b, err)
	}
	if err := s.Close(); err == nil || errors.Is(err, ErrNoUserPCs) {
		t.Fatalf("Close = %v, want the read failure alone", err)
	}
	if info := s.Info(); info.TotalSamples != 0 || info.NonUserSamples != 0 {
		t.Errorf("Info counts an invalid batch: %d samples, %d non-user", info.TotalSamples, info.NonUserSamples)
	}
}

// TestStartRefusesProfiledModule checks that Start refuses a context one of
// whose modules loaded with the module-profiled callback enabled, before it
// claims the device, and that Close reports one loaded during a session.
func TestStartRefusesProfiledModule(t *testing.T) {
	const profiledCtx, cleanCtx, lateCtx = 0x7101, 0x7102, 0x7103
	counts := map[driver.Context]int{profiledCtx: 2}
	old := profiledModules
	profiledModules = func(ctx driver.Context) int { return counts[ctx] }
	t.Cleanup(func() { profiledModules = old })

	s, err := startSession(profiledCtx, testPublicConfig(), testPublicControlAPI(), testPublicInventory, testPublicNames, testPublicEmptyQuery)
	if s != nil || !errors.Is(err, ErrModuleProfiled) || !strings.Contains(err.Error(), ": 2 in the sampled context") {
		t.Fatalf("startSession on a profiled context = %v, %v; want ErrModuleProfiled naming 2 modules", s, err)
	}
	// The refusal held nothing: another context starts and closes cleanly.
	s, err = startSession(cleanCtx, testPublicConfig(), testPublicControlAPI(), testPublicInventory, testPublicNames, testPublicEmptyQuery)
	if err != nil {
		t.Fatalf("startSession after a refusal: %v", err)
	}
	if err := s.Close(); err != nil {
		t.Fatalf("Close on a clean context: %v", err)
	}

	s, err = startSession(lateCtx, testPublicConfig(), testPublicControlAPI(), testPublicInventory, testPublicNames, testPublicEmptyQuery)
	if err != nil {
		t.Fatal(err)
	}
	counts[lateCtx] = 1
	if err := s.Close(); !errors.Is(err, ErrModuleProfiled) || errors.Is(err, ErrNoUserPCs) {
		t.Fatalf("Close after a module loaded profiled mid-session = %v, want ErrModuleProfiled alone", err)
	}
	if !s.Info().Closed {
		t.Error("session left open")
	}
}
