//go:build !linux

package weightipc

type stubDriver struct{}

func defaultDriver() Driver { return stubDriver{} }

func (stubDriver) DeviceUUID(int) (string, error)                           { return "", ErrUnsupported }
func (stubDriver) VMMGranularity(int) (int64, error)                        { return 0, ErrUnsupported }
func (stubDriver) CreateVMM(int, int64) (uint64, int, DevicePtr, error)     { return 0, -1, 0, ErrUnsupported }
func (stubDriver) ImportVMM(int, int, int64, Access) (DevicePtr, error)     { return 0, ErrUnsupported }
func (stubDriver) UnmapVMM(DevicePtr, int64) error                          { return ErrUnsupported }
func (stubDriver) ReleaseVMM(uint64) error                                  { return ErrUnsupported }
func (stubDriver) AllocIPC(int, int64) (DevicePtr, int64, IPCHandle, error) { return 0, 0, IPCHandle{}, ErrUnsupported }
func (stubDriver) FreeIPC(DevicePtr) error                                  { return ErrUnsupported }
func (stubDriver) OpenIPC(int, IPCHandle) (DevicePtr, error)                { return 0, ErrUnsupported }
func (stubDriver) CloseIPC(DevicePtr) error                                 { return ErrUnsupported }
func (stubDriver) CopyHtoD(DevicePtr, []byte) error                         { return ErrUnsupported }
func (stubDriver) CopyDtoH([]byte, DevicePtr) error                         { return ErrUnsupported }
