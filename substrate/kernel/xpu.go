package latencykernel

import (
	"fmt"
	"strings"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
)

const (
	// b60NIXLRDMABytesPerSecond is the measured intra-node KV transfer slope for
	// vLLM NixlConnector over RDMA UCX (UCX_TLS=ib,rc,ze_copy, v0.35.0) on Intel Arc Pro B60
	// (qwen3-1p1d decode.log: 144 MiB median 25.19 ms, 1152 MiB median 71.48 ms -> ~20 GB/s).
	b60NIXLRDMABytesPerSecond = 20.0e9

	// b60NIXLRDMAPostFloor is the measured NIXL RDMA per-transfer handshake/sync floor
	// on Intel Arc Pro B60 (~20 ms).
	b60NIXLRDMAPostFloor = 20 * time.Millisecond

	// b60NIXLCrossNUMABytesPerSecond and b60NIXLCrossNUMAFloor capture the effective
	// cross-NUMA / multi-rank (TP>1) NIXL RDMA transfer degradation observed on 8x B60
	// (qwen25-2p1d decode.log: 28 MiB median 25.73 ms, 224 MiB median 36.14 ms, P90 171.05 ms).
	b60NIXLCrossNUMABytesPerSecond = 10.0e9
	b60NIXLCrossNUMAFloor          = 25 * time.Millisecond

	// b60NIXLTCPBytesPerSecond is the calibrated effective intra-node KV transfer rate for
	// vLLM NixlConnector over TCP + ze_copy (without RDMA) on Intel Arc Pro B60
	// (PD-TCP-VALIDATION-20261217.md: 0.150 GB/s achieves 9.65% E2E Mean APE across 30 windows).
	b60NIXLTCPBytesPerSecond = 0.15e9
)

func isXPUPDConnectorSupported(connector string) bool {
	return strings.EqualFold(connector, "nixl") || strings.EqualFold(connector, "NixlConnector")
}

func xpuPDTransferRates(chip hardware.Chip, pd *deployment.PDTransfer, tp int, defaultRate float64, defaultFloor time.Duration) (float64, time.Duration, error) {
	if chip.EffectivePlatform() != "xpu" || pd == nil {
		return defaultRate, defaultFloor, nil
	}
	if !isXPUPDConnectorSupported(pd.Connector) {
		return 0, 0, fmt.Errorf("B60 XPU P/D disaggregation supports only NixlConnector (got %q)", pd.Connector)
	}
	switch pd.EffectiveTransport() {
	case "rdma":
		if tp > 1 {
			return b60NIXLCrossNUMABytesPerSecond, b60NIXLCrossNUMAFloor, nil
		}
		return b60NIXLRDMABytesPerSecond, b60NIXLRDMAPostFloor, nil
	case "tcp":
		return b60NIXLTCPBytesPerSecond, defaultFloor, nil
	default:
		return 0, 0, fmt.Errorf("B60 XPU NIXL P/D transfer supports only rdma or tcp transport (got %q)", pd.Transport)
	}
}
