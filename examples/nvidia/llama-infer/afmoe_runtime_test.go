package main

import (
	"reflect"
	"slices"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

func TestAfmoeRuntimeClosedWithoutPreparation(t *testing.T) {
	if decoder, err := newAfmoeDecoder(nil, nil, nil, 0, false); decoder != nil || err == nil {
		t.Fatalf("unprepared runtime accepted: decoder=%v error=%v", decoder, err)
	}
	var decoder *afmoeDecoder
	if err := decoder.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := decoder.forward(0, 0, true); err == nil {
		t.Fatal("unprepared forward entered execution")
	}
	if err := decoder.emitDecodeStep(func(*cudalaunch.Launcher, ...any) error { return nil }); err == nil {
		t.Fatal("unprepared emitDecodeStep entered execution")
	}
	if err := (&afmoeDecoder{}).Close(); err != nil {
		t.Fatal(err)
	}
}

func afmoeDevSlice[T any](t *testing.T, dev *cuda.Device, next *driver.DevicePtr, n int) cudamem.Slice[T] {
	t.Helper()
	p := *next
	var zero T
	sz := unsafe.Sizeof(zero)
	bytes := uintptr(n) * sz
	*next += driver.DevicePtr((bytes + 255) &^ 255)
	s, ok := fakeDeviceSliceLen[T](p, n)
	if !ok {
		t.Fatal("fakeDeviceSliceLen failed")
	}
	v := reflect.ValueOf(&s).Elem()
	for _, fn := range []struct {
		name string
		val  uint64
	}{{"cap", uint64(n)}, {"elemSize", uint64(sz)}} {
		f := v.FieldByName(fn.name)
		if !f.IsValid() {
			t.Fatalf("cudamem.Slice missing %s field", fn.name)
		}
		if f.Kind() == reflect.Int {
			reflect.NewAt(f.Type(), unsafe.Pointer(f.UnsafeAddr())).Elem().SetInt(int64(fn.val))
		} else {
			reflect.NewAt(f.Type(), unsafe.Pointer(f.UnsafeAddr())).Elem().SetUint(fn.val)
		}
	}
	allocField := v.FieldByName("alloc")
	if !allocField.IsValid() {
		t.Fatal("cudamem.Slice missing alloc field")
	}
	allocPtr := reflect.New(allocField.Type().Elem())
	allocElem := allocPtr.Elem()
	ptrF := allocElem.FieldByName("ptr")
	reflect.NewAt(ptrF.Type(), unsafe.Pointer(ptrF.UnsafeAddr())).Elem().SetUint(uint64(p))
	bytesF := allocElem.FieldByName("bytes")
	reflect.NewAt(bytesF.Type(), unsafe.Pointer(bytesF.UnsafeAddr())).Elem().SetUint(uint64(bytes))
	devF := allocElem.FieldByName("device")
	reflect.NewAt(devF.Type(), unsafe.Pointer(devF.UnsafeAddr())).Elem().Set(reflect.ValueOf(dev))
	reflect.NewAt(allocField.Type(), unsafe.Pointer(allocField.UnsafeAddr())).Elem().Set(allocPtr)
	return s
}

func TestAfmoeEmitDecodeStep(t *testing.T) {
	dev := new(cuda.Device)
	next := driver.DevicePtr(0x10000)
	weight := func(n int) deviceWeight {
		return deviceWeight{buf: afmoeDevSlice[uint16](t, dev, &next, n), dtype: weightBF16}
	}
	cfg := &afmoeConfig{
		ModelConfig: ModelConfig{
			VocabSize:         8,
			HiddenSize:        4,
			IntermediateSize:  6,
			NumHiddenLayers:   2,
			NumAttentionHeads: 2,
			NumKeyValueHeads:  1,
			ExplicitHeadDim:   8,
			MaxSeqLen:         16,
			RmsNormEps:        1e-5,
			RopeTheta:         10000,
		},
		MoEIntermediateSize: 4,
		NumDenseLayers:      1,
		SlidingWindow:       4,
		NumExperts:          128,
		NumExpertsPerTok:    2,
		RouteNorm:           true,
		RouteScale:          1.0,
		LayerTypes:          []string{"sliding_attention", "full_attention"},
	}
	h, q, kv := cfg.HiddenSize, cfg.NumAttentionHeads*cfg.HeadDim(), cfg.NumKeyValueHeads*cfg.HeadDim()
	const ctx = 8
	f32 := make(map[string]cudamem.Slice[float32])
	for name, n := range map[string]int{
		"x": h, "norm": h, "q": q, "gate": q, "attention": q,
		"projected": h, "mlp": h, "post": h, "final": h, "logits": cfg.VocabSize,
		"dense_act": cfg.IntermediateSize, "route_logits": cfg.NumExperts, "route_weights": cfg.NumExpertsPerTok,
		"shared_act": cfg.MoEIntermediateSize, "shared_out": h,
		"routed_act": cfg.NumExpertsPerTok * cfg.MoEIntermediateSize, "routed_out": cfg.NumExpertsPerTok * h,
	} {
		f32[name] = afmoeDevSlice[float32](t, dev, &next, n)
	}
	tables := &afmoeExpertTables{
		gate:         afmoeDevSlice[uint64](t, dev, &next, 128),
		up:           afmoeDevSlice[uint64](t, dev, &next, 128),
		down:         afmoeDevSlice[uint64](t, dev, &next, 128),
		dev:          dev,
		hidden:       h,
		intermediate: cfg.MoEIntermediateSize,
	}
	layers := make([]afmoeBoundLayer, 2)
	for i := range layers {
		inter := cfg.IntermediateSize
		if i >= cfg.NumDenseLayers {
			inter = cfg.MoEIntermediateSize
		}
		layers[i] = afmoeBoundLayer{
			q:         weight(q * h),
			k:         weight(kv * h),
			v:         weight(kv * h),
			gate:      weight(q * h),
			o:         weight(h * q),
			inputNorm: afmoeDevSlice[float32](t, dev, &next, h),
			postAttn:  afmoeDevSlice[float32](t, dev, &next, h),
			preMLP:    afmoeDevSlice[float32](t, dev, &next, h),
			postMLP:   afmoeDevSlice[float32](t, dev, &next, h),
			qNorm:     afmoeDevSlice[float32](t, dev, &next, cfg.HeadDim()),
			kNorm:     afmoeDevSlice[float32](t, dev, &next, cfg.HeadDim()),
			gateMLP:   weight(inter * h),
			upMLP:     weight(inter * h),
			downMLP:   weight(h * inter),
			router:    weight(cfg.NumExperts * h),
			bias:      afmoeDevSlice[float32](t, dev, &next, cfg.NumExperts),
			tables:    tables,
			keys:      afmoeDevSlice[float32](t, dev, &next, ctx*kv),
			values:    afmoeDevSlice[float32](t, dev, &next, ctx*kv),
		}
	}
	d := &afmoeDecoder{
		dev:       dev,
		cfg:       cfg,
		context:   ctx,
		core:      &afmoeCoreModule{mod: 1, embedding: 10, embeddingAt: 11, linear: 12, linearAt: 13, residual: 14, argmax: 15},
		attn:      &afmoeAttentionModule{mod: 2, headNorm: 20, headNormAt: 21, rope: 22, ropeAt: 23, decode: 24, decodeAt: 25, gate: 26},
		moe:       &afmoeMoEKernels{mod: 3, dev: dev, routerLinearFn: 30, routeFn: 31, gateUpFn: 32, downFn: 33, selectedGateFn: 34, selectedDownFn: 35, combineFn: 36, clearFaultFn: 37},
		embedding: weight(cfg.VocabSize * h),
		lmHead:    weight(cfg.VocabSize * h),
		finalNorm: afmoeDevSlice[float32](t, dev, &next, h),
		layers:    layers,
		f32:       f32,
		token:     afmoeDevSlice[int32](t, dev, &next, 3),
		routes:    afmoeDevSlice[int32](t, dev, &next, cfg.NumExpertsPerTok),
		fault:     afmoeDevSlice[int32](t, dev, &next, 1),
		dec:       &afmoeDecodeModule{mod: 4, embedNormAt: 40, addNorm: 41, qkvgAt: 42, qkNormRoPEAt: 43, argmax: 44, scoresAt: 45, outputAt: 46},
		decScratch: afmoeDecodeScratch{
			scores: afmoeDevSlice[float32](t, dev, &next, cfg.NumAttentionHeads*ctx),
			ints:   afmoeDevSlice[int32](t, dev, &next, 3*afmoeArgmaxBlocks+1),
		},
	}
	emitted := func() []driver.Function {
		t.Helper()
		var fns []driver.Function
		err := d.emitDecodeStep(func(l *cudalaunch.Launcher, _ ...any) error {
			desc, err := l.Describe()
			if err != nil {
				return err
			}
			fns = append(fns, desc.Function)
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		return fns
	}
	// want lists the step's kernels around the given attention kernels:
	// the split pair by default, the original attention and gate kernels
	// under LLAMA_AFMOE_DECODE_EXACT=1.
	want := func(attention ...driver.Function) []driver.Function {
		var fns []driver.Function
		add := func(f ...driver.Function) { fns = append(fns, f...) }
		add(40) // embedNormAt: embedding + layer 0 inputNorm
		// Layer 0: sliding dense
		add(42, 43)       // qkvgAt, qkNormRoPEAt
		add(attention...) // attention (+ gate)
		add(12, 41)       // o, addNorm: postAttn + residual + preMLP
		add(32, 33)       // denseGateUp, denseDown
		add(41)           // addNorm: postMLP + residual + layer 1 inputNorm
		// Layer 1: full MoE
		add(42, 43)
		add(attention...)
		add(12, 41)
		add(37, 30, 31, 32, 33, 34, 35, 36) // MoE (clearFault, routerLinear, route, sharedGateUp, sharedDown, selectedGate, selectedDown, combine)
		add(41)                             // addNorm: postMLP + residual + final norm
		add(12, 44)                         // lm_head, argmax
		return fns
	}
	if got, want := emitted(), want(45, 46); !slices.Equal(got, want) {
		t.Fatalf("emitted decode kernels = %v, want %v", got, want)
	}
	d.exactAttention = true
	if got, want := emitted(), want(25, 26); !slices.Equal(got, want) {
		t.Fatalf("exact attention: emitted decode kernels = %v, want %v", got, want)
	}
}
