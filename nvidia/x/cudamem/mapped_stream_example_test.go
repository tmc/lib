package cudamem_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudamem"
)

func ExampleNewMappedStreamBridge() {
	cfg := cudamem.MappedStreamConfig{
		FrameWidth:    320,
		FrameHeight:   200,
		TokenRingSize: 4096,
		TotalSMs:      48,
	}
	bridge, err := cudamem.NewMappedStreamBridge(cfg)
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	if err := bridge.SetSMBudget(36, 10, 2); err != nil {
		fmt.Println("error:", err)
		return
	}
	bridge.PushDoomKeys(0x05)
	bridge.PublishDeviceFrame(500, 2048, 1.25, []byte("IDDQD"), []byte{0x10, 0x20, 0x30})

	snap := bridge.Snapshot()
	cmd := bridge.LatestCommand()
	fmt.Printf("bytes=%d frame_seq=%d steps=%d tokens=%d loss=%.2f sms=(%d,%d,%d) keys=%#x text=%q fb0=%#x\n",
		cfg.TotalMappedBytes(),
		snap.FrameSeq,
		snap.Steps,
		snap.Tokens,
		snap.Loss,
		snap.TrainSMs,
		snap.ServeSMs,
		snap.SimSMs,
		cmd.DoomKeyMask,
		snap.RecentText,
		snap.FramePixels[0],
	)

	// Output:
	// bytes=68224 frame_seq=1 steps=500 tokens=2048 loss=1.25 sms=(36,10,2) keys=0x5 text="IDDQD" fb0=0x10
}
