package cudamega_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"math"
	"math/rand/v2"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/corun"
	"github.com/tmc/lib/nvidia/x/cudamega"
)

// shippedTiles are the background tile sources the package launches, each
// with the digest that keys its block times and the native test that
// records them.
var shippedTiles = []struct {
	name   string
	source func() string
	digest func() string
	rerun  string
}{
	{"background", cudamega.BackgroundKernelSource, cudamega.BackgroundKernelDigest, "TestNativeBackgroundBlockTime"},
	{"traffic", cudamega.BackgroundTrafficKernelSource, cudamega.BackgroundTrafficKernelDigest, "TestNativeBackgroundTrafficBlockTime"},
}

// sourceDigest is the digest a tile source keys its block times by,
// computed here rather than by the package.
func sourceDigest(src string) string {
	sum := sha256.Sum256([]byte(src))
	return hex.EncodeToString(sum[:8])
}

// measured reports whether some block time is recorded for digest.
func measured(digest string) bool {
	return len(cudamega.BlockTimes(digest)) > 0
}

// TestBackgroundBlockTimesMeasured fails when a tile's source changes
// without a new device measurement, which would make every lookup for
// that tile return ErrUnmeasured, and when a recorded row is keyed to a
// source no tile ships, which no lookup can reach.
func TestBackgroundBlockTimesMeasured(t *testing.T) {
	shipped := make(map[string]bool)
	for _, tile := range shippedTiles {
		d := sourceDigest(tile.source())
		if got := tile.digest(); got != d {
			t.Errorf("%s tile: package digest %s, want %s", tile.name, got, d)
		}
		shipped[d] = true
		if !measured(d) {
			t.Errorf("%s tile: no measured block times for source %s: rerun %s on each device and record them in blocktime.go", tile.name, d, tile.rerun)
		}
		for _, b := range cudamega.BlockTimes(d) {
			if !nvrtcRE.MatchString(b.NVRTC) {
				t.Errorf("row %v: NVRTC %q is not a major.minor version; no lookup can reach it", b.BlockKey, b.NVRTC)
			}
		}
	}
	for _, k := range cudamega.BlockTimeKernels() {
		if !shipped[k] {
			t.Errorf("block time recorded for tile source %s, which no tile ships", k)
			shipped[k] = true // report each once
		}
	}
}

// TestBackgroundBlockTimesMeasuredMutants checks that an edit to either
// tile source, with no new measurement, leaves it unmeasured.
func TestBackgroundBlockTimesMeasuredMutants(t *testing.T) {
	for _, tile := range shippedTiles {
		src := tile.source()
		if d := sourceDigest(src + "\n"); measured(d) {
			t.Errorf("%s tile with a newline appended: digest %s has recorded block times", tile.name, d)
		}
		if d := sourceDigest(strings.Replace(src, "__device__", "__device__ ", 1)); measured(d) {
			t.Errorf("%s tile with one space added: digest %s has recorded block times", tile.name, d)
		}
	}
}

// trafficKinds returns every [cudamega.BackgroundTraffic] the package
// names, from TrafficNone up to the first it does not.
func trafficKinds() []cudamega.BackgroundTraffic {
	var ks []cudamega.BackgroundTraffic
	for k := cudamega.TrafficNone; !strings.HasPrefix(k.String(), "BackgroundTraffic("); k++ {
		ks = append(ks, k)
	}
	return ks
}

// unmeasuredKinds returns the kinds of tile with no row among rows(d),
// where d is the digest of the source that kind of tile compiles.
func unmeasuredKinds(rows func(kernel string) []cudamega.BlockTime) []cudamega.BackgroundTraffic {
	var bad []cudamega.BackgroundTraffic
	for _, k := range trafficKinds() {
		d := cudamega.BackgroundTile{Traffic: k}.BlockKey("", "", 0).Kernel
		if !slices.ContainsFunc(rows(d), func(b cudamega.BlockTime) bool { return b.Traffic == k }) {
			bad = append(bad, k)
		}
	}
	return bad
}

// TestBackgroundTrafficKindsMeasured fails when a kind of background
// tile has no block time recorded for the source it compiles, so that
// OpenGreenTile refuses every tile of that kind.
func TestBackgroundTrafficKindsMeasured(t *testing.T) {
	if got, want := len(trafficKinds()), 4; got < want {
		t.Fatalf("found %d traffic kinds %v, want at least %d (none, sleep, l2, dram)", got, trafficKinds(), want)
	}
	for _, k := range unmeasuredKinds(cudamega.BlockTimes) {
		t.Errorf("%v tile: no block time recorded for source %s: rerun TestNativeBackgroundTrafficBlockTime (or TestNativeBackgroundBlockTime for none) with CUDAMEGA_BG_TRAFFIC=%v and record it in blocktime.go",
			k, cudamega.BackgroundTile{Traffic: k}.BlockKey("", "", 0).Kernel, k)
	}
}

// TestBackgroundTrafficKindsMeasuredMutants checks that dropping one
// kind's rows from the recorded block times leaves exactly that kind
// unmeasured.
func TestBackgroundTrafficKindsMeasuredMutants(t *testing.T) {
	for _, drop := range trafficKinds() {
		rows := func(kernel string) []cudamega.BlockTime {
			return slices.DeleteFunc(cudamega.BlockTimes(kernel), func(b cudamega.BlockTime) bool { return b.Traffic == drop })
		}
		if got := unmeasuredKinds(rows); !slices.Equal(got, []cudamega.BackgroundTraffic{drop}) {
			t.Errorf("with the %v rows dropped, unmeasured kinds %v, want [%v]", drop, got, drop)
		}
	}
}

// A fakeClock is a host clock that moves only when a fake advances it.
type fakeClock struct{ t time.Time }

func (c *fakeClock) Now() time.Time { return c.t }

func (c *fakeClock) Sleep(ctx context.Context, d time.Duration) error {
	c.t = c.t.Add(d)
	return nil
}

// A fakeDecoder takes step to decode a token, 1+slow times as long while
// its tile runs, with ±1% noise, and returns the token plus one.
type fakeDecoder struct {
	clock *fakeClock
	rng   *rand.Rand
	step  time.Duration
	slow  float64
	tile  *fakeTile
	pos   []int
	fail  error
}

func (d *fakeDecoder) StepDecode(ctx context.Context, tok int32, pos int) (int32, error) {
	if d.fail != nil {
		return 0, d.fail
	}
	f := 1 + 0.02*(d.rng.Float64()-0.5)
	if d.tile != nil && d.tile.running {
		f *= 1 + d.slow
	}
	d.clock.t = d.clock.t.Add(time.Duration(f * float64(d.step)))
	d.pos = append(d.pos, pos)
	return tok + 1, nil
}

// A fakeTile is a TileDevice whose CTAs each run a block every block of
// the fake clock until they yield or spend their budget.
type fakeTile struct {
	clock    *fakeClock
	ctas     int
	block    time.Duration
	abort    uint32
	running  bool
	yielded  bool
	start    time.Time
	budget   uint64
	yields   int
	launches int
}

func (f *fakeTile) Launch(budget uint64) error {
	f.launches++ // a device would run a second launch beside the first
	f.running, f.yielded, f.start, f.budget = true, false, f.clock.t, budget
	return nil
}

func (f *fakeTile) Yield() error {
	f.yields++
	f.yielded = true
	return nil
}

func (f *fakeTile) Wait(ctx context.Context) (uint64, uint32, error) {
	if !f.running {
		return 0, 0, errors.New("fake tile: wait without launch")
	}
	f.running = false
	per := uint64(f.clock.t.Sub(f.start) / f.block)
	if !f.yielded {
		per = f.budget // it ran until its budget was spent
	}
	per = min(per, f.budget)
	return per * uint64(f.ctas), f.abort, nil
}

func newTileBackground(clock *fakeClock, tile *fakeTile) *cudamega.TileBackground {
	return &cudamega.TileBackground{
		Device: tile, CTAs: tile.ctas, BlockFLOPs: 1000, Budget: 1 << 20,
		Window: 10 * time.Millisecond, Now: clock.Now, Sleep: clock.Sleep,
	}
}

func TestTileBackground(t *testing.T) {
	ctx := context.Background()
	clock := &fakeClock{}
	tile := &fakeTile{clock: clock, ctas: 4, block: 10 * time.Microsecond}
	b := newTileBackground(clock, tile)

	w, err := b.Solo(ctx)
	if err != nil {
		t.Fatal(err)
	}
	// 10 ms of 10 µs blocks on 4 CTAs at 1000 FLOPs a block.
	if w.Units != 4000*1000 || w.Time != 10000 || tile.yields != 1 {
		t.Errorf("solo: %+v after %d yields, want 4e6 FLOPs in 10000 µs after 1", w, tile.yields)
	}
	if _, err := b.Stop(ctx); err == nil {
		t.Error("Stop without Start returned no error")
	}
	if err := b.Start(ctx); err != nil {
		t.Fatal(err)
	}
	if err := b.Start(ctx); err == nil || tile.launches != 2 {
		t.Errorf("second Start returned %v after %d launches, want an error and no third launch", err, tile.launches)
	}
	if _, err := b.Stop(ctx); err != nil {
		t.Fatal(err)
	}

	// A budget the window outlasts.
	b.Budget = 100
	if _, err := b.Solo(ctx); !errors.Is(err, cudamega.ErrBudgetSpent) {
		t.Errorf("solo with a budget of 100 blocks over 1000 block times: %v, want ErrBudgetSpent", err)
	}
	b.Budget = 1 << 20
	tile.abort = 3
	if _, err := b.Solo(ctx); err == nil {
		t.Error("solo with an abort cause returned no error")
	}
}

// TestDeviceWiring runs Run on a DecodeForeground and a TileBackground
// that share one fake clock: steps take 1+slow times as long while the
// tile runs, and the tile's rate beside the steps is its solo rate.
func TestDeviceWiring(t *testing.T) {
	for _, tt := range []struct {
		slow         float64
		minAttain    float64
		maxAttain    float64
		worthWithin  float64
		wantSlowdown float64
	}{
		{0.02, 0.95, 1, 0.01, 0.02},
		{0.20, 0, 0.05, 0.01, 0.20},
	} {
		clock := &fakeClock{}
		tile := &fakeTile{clock: clock, ctas: 16, block: 10 * time.Microsecond}
		dec := &fakeDecoder{clock: clock, rng: rand.New(rand.NewPCG(2, 2)), step: 2 * time.Millisecond, slow: tt.slow, tile: tile}
		g := corun.GPU{
			Name:       "fake",
			L2Bytes:    24 << 20,
			Foreground: &corun.DecodeForeground{Decoder: dec, Weights: 2 << 30, Now: clock.Now},
			Background: newTileBackground(clock, tile),
		}
		r, err := corun.Run(context.Background(), corun.Plan{Steps: 25, Warmup: 5, Blocks: 8}, g)
		if err != nil {
			t.Fatal(err)
		}
		gr := r.GPUs[0]
		if a := gr.Attainment.Value; a < tt.minAttain || a > tt.maxAttain {
			t.Errorf("slow %v: attainment %.3f, want in [%v, %v]\n%v", tt.slow, a, tt.minAttain, tt.maxAttain, gr)
		}
		if math.Abs(gr.Worth.Value-1) > tt.worthWithin {
			t.Errorf("slow %v: worth %.4f, want 1 within %v\n%v", tt.slow, gr.Worth.Value, tt.worthWithin, gr)
		}
		if math.Abs(gr.P50.Value-tt.wantSlowdown) > 0.01 {
			t.Errorf("slow %v: p50 change %.4f, want %v\n%v", tt.slow, gr.P50.Value, tt.wantSlowdown, gr)
		}
	}
}

// gb10NVRTC is the NVRTC version the GB10 rows were measured under.
const gb10NVRTC = "13.5"

// nvrtcRE matches a [cudamega.BlockKey].NVRTC as NVRTCVersion forms it.
var nvrtcRE = regexp.MustCompile(`^[0-9]+\.[0-9]+$`)

func TestLookupBlockTime(t *testing.T) {
	const kernel = "05bc7728ba2541a2"
	key := cudamega.BlockKey{Kernel: kernel, NVRTC: gb10NVRTC, Arch: "sm_121", SMs: 48, Iters: 1024}
	b, err := cudamega.LookupBlockTime(key)
	if err != nil || b.Time != 12927*time.Nanosecond {
		t.Errorf("LookupBlockTime(%v) = %+v, %v; want the GB10 sweep's 12.927µs", key, b, err)
	}
	if got := (cudamega.BackgroundTile{Iters: 1024}).BlockKey(gb10NVRTC, "sm_121", 48); got != key {
		t.Errorf("BlockKey of the compute-only tile = %+v, want %+v", got, key)
	}
	traffic := cudamega.BackgroundTrafficKernelDigest()
	for _, tt := range []struct {
		name string
		key  cudamega.BlockKey
	}{
		{"between measured points", cudamega.BlockKey{Kernel: kernel, NVRTC: gb10NVRTC, Arch: "sm_121", SMs: 48, Iters: 40000}},
		{"other SM count", cudamega.BlockKey{Kernel: kernel, NVRTC: gb10NVRTC, Arch: "sm_121", SMs: 24, Iters: 1024}},
		{"other arch", cudamega.BlockKey{Kernel: kernel, NVRTC: gb10NVRTC, Arch: "sm_100", SMs: 48, Iters: 1024}},
		{"other nvrtc", cudamega.BlockKey{Kernel: kernel, NVRTC: "13.0", Arch: "sm_121", SMs: 48, Iters: 1024}},
		{"no nvrtc", cudamega.BlockKey{Kernel: kernel, Arch: "sm_121", SMs: 48, Iters: 1024}},
		{"other kernel", cudamega.BlockKey{Kernel: "0000000000000000", NVRTC: gb10NVRTC, Arch: "sm_121", SMs: 48, Iters: 1024}},
		{"traffic on the compute kernel", cudamega.BlockKey{Kernel: kernel, NVRTC: gb10NVRTC, Arch: "sm_121", SMs: 48, Iters: 1024, Traffic: cudamega.TrafficL2, Footprint: 1 << 20, ReadBytes: 4096}},
		{"sleep", cudamega.BackgroundTile{Traffic: cudamega.TrafficSleep, SleepNs: 10000}.BlockKey(gb10NVRTC, "sm_121", 48)},
		{"l2", cudamega.BackgroundTile{Iters: 1024, Traffic: cudamega.TrafficL2, Footprint: 1 << 20, ReadBytes: 4096}.BlockKey(gb10NVRTC, "sm_121", 48)},
		{"dram", cudamega.BackgroundTile{Iters: 1024, Traffic: cudamega.TrafficDRAM, Footprint: 1 << 30, ReadBytes: 4096}.BlockKey(gb10NVRTC, "sm_121", 48)},
	} {
		if _, err := cudamega.LookupBlockTime(tt.key); !errors.Is(err, cudamega.ErrUnmeasured) {
			t.Errorf("%s: LookupBlockTime(%v): %v, want ErrUnmeasured", tt.name, tt.key, err)
		}
	}
	for _, tile := range []cudamega.BackgroundTile{
		{Traffic: cudamega.TrafficSleep, SleepNs: 10000},
		{Traffic: cudamega.TrafficL2, Footprint: 1 << 20, ReadBytes: 4096},
		{Traffic: cudamega.TrafficDRAM, Footprint: 1 << 30, ReadBytes: 4096},
	} {
		k := tile.BlockKey(gb10NVRTC, "sm_121", 48)
		if k.Kernel != traffic || k.NVRTC != gb10NVRTC || k.Traffic != tile.Traffic || k.Footprint != tile.Footprint || k.ReadBytes != tile.ReadBytes || k.SleepNs != tile.SleepNs {
			t.Errorf("BlockKey of %+v = %+v: want the traffic kernel %s and the tile's parameters", tile, k, traffic)
		}
	}
	for _, tt := range []struct {
		tile cudamega.BackgroundTile
		want time.Duration
	}{
		{cudamega.BackgroundTile{Traffic: cudamega.TrafficSleep, SleepNs: 12000}, 12800 * time.Nanosecond},
		{cudamega.BackgroundTile{Traffic: cudamega.TrafficL2, Footprint: 4 << 20, ReadBytes: 16384}, 2376 * time.Nanosecond},
		{cudamega.BackgroundTile{Traffic: cudamega.TrafficDRAM, Footprint: 3 << 29, ReadBytes: 16384}, 4253 * time.Nanosecond},
	} {
		k := tt.tile.BlockKey(gb10NVRTC, "sm_121", 48)
		if b, err := cudamega.LookupBlockTime(k); err != nil || b.Time != tt.want {
			t.Errorf("LookupBlockTime(%v) = %v, %v; want the GB10 run's %v", k, b.Time, err, tt.want)
		}
	}
}
