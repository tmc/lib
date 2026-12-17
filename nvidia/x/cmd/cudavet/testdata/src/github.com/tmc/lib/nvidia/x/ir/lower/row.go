package lower

type RowKernel struct{}
type RowLaunch struct{}

func (RowKernel) Launch(rows int) RowLaunch { return RowLaunch{} }
