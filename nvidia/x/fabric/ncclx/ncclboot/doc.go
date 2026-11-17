// Package ncclboot creates one NCCL communicator rank per process, so a
// communicator can span processes and hosts.
//
// [ConfigFromEnv] reads the launch from the environment:
//
//	NCCLBOOT_RANK         rank of this process, 0 <= rank < nranks
//	NCCLBOOT_NRANKS       number of ranks in the communicator
//	NCCLBOOT_LOCAL_RANK   CUDA device ordinal of this rank on its host
//	NCCLBOOT_ROOT_ADDR    host:port where rank 0 serves the unique id
//	NCCLBOOT_LISTEN_ADDR  address rank 0 listens on (default ":port")
//	NCCLBOOT_ID_FILE      shared-filesystem path, instead of ROOT_ADDR
//	NCCLBOOT_LAUNCH_ID    optional token every rank of one launch shares
//	NCCLBOOT_TIMEOUT      bootstrap timeout (default 2m)
//
// [ShareID] distributes the unique id. Rank 0 calls nccl.GetUniqueId and
// serves it over TCP to the other nranks-1 ranks, which dial with backoff
// until the timeout. Every frame carries a versioned magic, nranks, rank and
// launch id, and both sides refuse a mismatch with an error naming the two
// values. With NCCLBOOT_ID_FILE, rank 0 instead renames the frame into place
// and the others poll for it.
//
// [InitComm] runs ShareID, makes the primary context of device LocalRank
// current, and calls nccl.CommInitRank:
//
//	cfg, err := ncclboot.ConfigFromEnv(os.Getenv)
//	if err != nil {
//		return err
//	}
//	runtime.LockOSThread()
//	r, err := ncclboot.InitComm(ctx, cfg)
//	if err != nil {
//		return err
//	}
//	defer r.Close()
//
// Command nccllaunch (github.com/tmc/lib/nvidia/x/cmd/nccllaunch) starts the
// processes and sets the environment.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package ncclboot
