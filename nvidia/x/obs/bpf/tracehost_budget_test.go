package bpf

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/ebpfhost"
	"github.com/tmc/lib/ebpfhost/bpfprobe"
)

func TestCheckBudget(t *testing.T) {
	for _, tt := range []struct {
		name             string
		threads, symbols int
		over             bool
	}{
		{"default set at bound", 16, 8, false},
		{"default set one over", 17, 8, true},
		{"go server default set", 40, 8, true},
		{"graph-sync at bound", 42, 3, false},
		{"graph-sync one over", 43, 3, true},
		{"one symbol at bound", 128, 1, false},
		{"one symbol one over", 129, 1, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := CheckBudget(tt.threads, tt.symbols)
			var be *BudgetError
			if got := errors.As(err, &be); got != tt.over {
				t.Fatalf("CheckBudget(%d, %d) = %v; want over budget %v", tt.threads, tt.symbols, err, tt.over)
			}
			if tt.over && be.Attachments() != 2*tt.threads*tt.symbols {
				t.Fatalf("Attachments = %d", be.Attachments())
			}
		})
	}
	for _, tt := range [][2]int{{0, 8}, {16, 0}, {-1, 1}} {
		if err := CheckBudget(tt[0], tt[1]); err == nil {
			t.Errorf("CheckBudget(%d, %d) accepted an empty probe set", tt[0], tt[1])
		}
	}
}

func TestBudgetErrorReportsWhatFits(t *testing.T) {
	err := CheckBudget(40, 8)
	for _, want := range []string{"40 threads x 8 symbols x 2 probes = 640 attachments exceeds 256", "16 threads fit 8 symbols", "3 symbols fit 40 threads"} {
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("error %q lacks %q", err, want)
		}
	}
	if SymbolBudget(40) != 3 || ThreadBudget(3) != 42 || SymbolBudget(0) != 0 {
		t.Fatal("budget inverse wrong")
	}
}

func threadsFrom(first, n int) []ThreadSnapshot {
	out := make([]ThreadSnapshot, n)
	for i := range out {
		out[i] = ThreadSnapshot{TID: uint32(first + i), Generation: uint64(1000 + first + i)}
	}
	return out
}

// TestAttachProbesRefusesBeforeAttaching fails if attachProbes reaches
// attach for a probe set over the budget, as a version that ignored the
// budget and let the kernel refuse halfway would.
func TestAttachProbesRefusesBeforeAttaching(t *testing.T) {
	config := func(tid, i int) bpfprobe.Config { return bpfprobe.Config{PID: tid, Tag: uint64(i), Return: i%2 == 1} }
	for _, tt := range []struct {
		name            string
		threads, probes int
		attached        bool
	}{
		{"fits", 16, 16, true},
		{"over by one thread", 17, 16, false},
		{"go server", 40, 16, false},
		{"unpaired", 2, 3, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var got []bpfprobe.Config
			called := false
			_, err := attachProbes(threadsFrom(100, tt.threads), tt.probes, config, func(c []bpfprobe.Config) (*bpfprobe.Group, error) {
				called = true
				got = c
				return nil, nil
			})
			if called != tt.attached {
				t.Fatalf("attach called %v, want %v (err %v)", called, tt.attached, err)
			}
			if !tt.attached {
				if err == nil {
					t.Fatal("over-budget probe set accepted")
				}
				return
			}
			if err != nil || len(got) != tt.threads*tt.probes {
				t.Fatalf("configs=%d err=%v", len(got), err)
			}
			if got[0].PID != 100 || got[tt.probes].PID != 101 || got[tt.probes+1].Tag != 1 || !got[1].Return {
				t.Fatalf("configs not one per thread and probe: %+v", got[:tt.probes+2])
			}
		})
	}
}

func TestExplicitThreads(t *testing.T) {
	all := threadsFrom(10, 5) // 10..14
	keep, err := explicitThreads(all, []int{13, 11})
	if err != nil {
		t.Fatal(err)
	}
	selected, excluded := selectThreads(all, keep)
	if !reflect.DeepEqual(selected, []ThreadSnapshot{all[1], all[3]}) || len(excluded) != 3 {
		t.Fatalf("selected=%v excluded=%v", selected, excluded)
	}
	for _, tt := range []struct {
		name string
		tids []int
	}{
		{"empty", nil}, {"absent", []int{11, 99}}, {"duplicate", []int{11, 11}}, {"invalid", []int{0}},
	} {
		if _, err := explicitThreads(all, tt.tids); err == nil {
			t.Errorf("%s: %v accepted", tt.name, tt.tids)
		}
	}
	if s, e := selectThreads(all, nil); len(s) != 5 || e != nil {
		t.Fatalf("nil selector: %v %v", s, e)
	}
}

// fakeSource returns events then blocks until ctx ends.
type fakeSource struct {
	events []bpfprobe.Event
	closed int
}

func (f *fakeSource) Read(ctx context.Context) (bpfprobe.Event, error) {
	if len(f.events) > 0 {
		e := f.events[0]
		f.events = f.events[1:]
		return e, nil
	}
	<-ctx.Done()
	return bpfprobe.Event{}, ctx.Err()
}

func (f *fakeSource) Close() error { f.closed++; return nil }

func event(pid, tid int) bpfprobe.Event {
	return bpfprobe.Event{PIDTGID: uint64(pid)<<32 | uint64(tid)}
}

func TestObserveCallingThreads(t *testing.T) {
	const pid = 100
	all := threadsFrom(100, 60)
	for _, tt := range []struct {
		name    string
		events  []bpfprobe.Event
		want    map[uint32]bool
		wantErr string
	}{
		{"callers", []bpfprobe.Event{event(pid, 103), event(pid, 140), event(pid, 103)}, map[uint32]bool{103: true, 140: true}, ""},
		{"idle", nil, nil, "no thread entered"},
		{"other process", []bpfprobe.Event{event(7, 103)}, nil, "unattached task"},
		{"unattached thread", []bpfprobe.Event{event(pid, 999)}, nil, "unattached task"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			src := &fakeSource{events: tt.events}
			var configs []bpfprobe.Config
			got, err := observeCallingThreads(context.Background(), pid, all, 8, 5*time.Millisecond, func(tid, i int) bpfprobe.Config {
				return bpfprobe.Config{PID: tid, Tag: uint64(2 * i)}
			}, func(c []bpfprobe.Config) (eventSource, error) {
				configs = c
				return src, nil
			})
			// 60 threads leave room for 4 of the 8 entries on each.
			if len(configs) != 60*4 || configs[3].Tag != 6 || configs[4].PID != 101 {
				t.Fatalf("discovery configs: %d", len(configs))
			}
			if src.closed != 1 {
				t.Fatalf("discovery group closed %d times", src.closed)
			}
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("err=%v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil || !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("got %v, %v; want %v", got, err, tt.want)
			}
		})
	}
	attach := func([]bpfprobe.Config) (eventSource, error) { t.Fatal("attached"); return nil, nil }
	if _, err := observeCallingThreads(context.Background(), pid, threadsFrom(1, 257), 8, time.Millisecond, nil, attach); err == nil {
		t.Error("discovery over 256 threads accepted")
	}
	if _, err := observeCallingThreads(context.Background(), pid, all, 8, 0, nil, attach); err == nil {
		t.Error("zero window accepted")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	src := &fakeSource{}
	if _, err := observeCallingThreads(ctx, pid, all, 8, time.Second, func(int, int) bpfprobe.Config { return bpfprobe.Config{} }, func([]bpfprobe.Config) (eventSource, error) { return src, nil }); !errors.Is(err, context.Canceled) {
		t.Errorf("canceled discovery: %v", err)
	}
}

func TestSelectCoverage(t *testing.T) {
	const pid = 100
	symbols := DefaultSymbols("driver")
	probes := make([]ebpfhost.Probe, 2*len(symbols))
	for i := range probes {
		probes[i] = ebpfhost.Probe{Path: "/lib/libcuda.so.1", Offset: uint64(0x1000 + i), Return: i%2 == 1}
	}
	src := func(events ...bpfprobe.Event) func([]bpfprobe.Config) (eventSource, error) {
		return func(c []bpfprobe.Config) (eventSource, error) {
			for _, cfg := range c {
				if cfg.Return || cfg.Offset != uint64(0x1000)+cfg.Tag {
					t.Fatalf("discovery probe is not an entry: %+v", cfg)
				}
			}
			return &fakeSource{events: events}, nil
		}
	}
	for _, tt := range []struct {
		name      string
		cfg       TraceHostConfig
		attach    func([]bpfprobe.Config) (eventSource, error)
		selection string
		threads   []uint32
		symbols   int
	}{
		{"all", TraceHostConfig{PID: pid}, src(), SelectAll, nil, 0},
		{"explicit", TraceHostConfig{PID: pid, Threads: []int{120, 101}}, src(), SelectExplicit, []uint32{101, 120}, 0},
		{"observed", TraceHostConfig{PID: pid, Symbols: symbols, SelectWindow: 5 * time.Millisecond}, src(event(pid, 130), event(pid, 102)), SelectObserved, []uint32{102, 130}, 4},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c := SnapshotCoverage{Threads: threadsFrom(100, 60), ProcessThreads: 60}
			if err := selectCoverageWith(&c, tt.cfg, probes, tt.attach); err != nil {
				t.Fatal(err)
			}
			if c.Selection != tt.selection || c.ProcessThreads != 60 || len(c.Threads)+len(c.Excluded) != 60 || len(c.SelectionSymbols) != tt.symbols {
				t.Fatalf("coverage %+v", c)
			}
			if tt.threads == nil {
				if len(c.Threads) != 60 || len(c.Excluded) != 0 {
					t.Fatalf("all: %d probed, %d excluded", len(c.Threads), len(c.Excluded))
				}
				return
			}
			var got []uint32
			for _, th := range c.Threads {
				got = append(got, th.TID)
			}
			if !reflect.DeepEqual(got, tt.threads) {
				t.Fatalf("threads %v, want %v", got, tt.threads)
			}
			if err := CheckBudget(len(c.Threads), len(symbols)); err != nil {
				t.Fatalf("selected threads do not fit: %v", err)
			}
			if tt.selection == SelectObserved && c.SelectionWindow != tt.cfg.SelectWindow {
				t.Fatalf("window %v", c.SelectionWindow)
			}
		})
	}
}

func TestValidateSelection(t *testing.T) {
	for _, tt := range []struct {
		name    string
		cfg     TraceHostConfig
		backend string
		ok      bool
	}{
		{"none tracefs", TraceHostConfig{}, "tracefs", true},
		{"explicit bpf", TraceHostConfig{Threads: []int{1}}, "bpf", true},
		{"window bpf", TraceHostConfig{SelectWindow: time.Second}, "bpf", true},
		{"tracefs", TraceHostConfig{Threads: []int{1}}, "tracefs", false},
		{"both", TraceHostConfig{Threads: []int{1}, SelectWindow: time.Second}, "bpf", false},
		{"rescan", TraceHostConfig{SelectWindow: time.Second, ThreadRescanInterval: time.Second}, "bpf", false},
	} {
		if err := validateSelection(tt.cfg, tt.backend); (err == nil) != tt.ok {
			t.Errorf("%s: %v", tt.name, err)
		}
	}
}

func TestSymbolSets(t *testing.T) {
	for _, layer := range []string{"driver", "runtime"} {
		graph, sync := "cuGraphLaunch", "cuStreamSynchronize"
		if layer == "runtime" {
			graph, sync = "cudaGraphLaunch", "cudaStreamSynchronize"
		}
		prev := maxAttachments
		for _, name := range []string{"serving", "launch-sync", "graph-sync"} {
			syms := SymbolSet(layer, name)
			if len(syms) == 0 || len(syms) >= prev {
				t.Errorf("%s/%s: %d symbols, not smaller than %d", layer, name, len(syms), prev)
			}
			prev = len(syms)
			has := map[string]bool{}
			for _, s := range syms {
				if _, l, ok := Arguments(s); !ok || l != layer || has[s] {
					t.Errorf("%s/%s: bad symbol %s", layer, name, s)
				}
				has[s] = true
			}
			if !has[graph] || !has[sync] {
				t.Errorf("%s/%s lacks %s or %s", layer, name, graph, sync)
			}
		}
		if !reflect.DeepEqual(SymbolSet(layer, "serving"), DefaultSymbols(layer)) {
			t.Errorf("%s: serving set is not the default", layer)
		}
	}
	if SymbolSet("driver", "bogus") != nil {
		t.Error("unknown set accepted")
	}
	s := SymbolSet("driver", "graph-sync")
	s[0] = "x"
	if SymbolSet("driver", "graph-sync")[0] == "x" {
		t.Error("SymbolSet aliases its table")
	}
}
