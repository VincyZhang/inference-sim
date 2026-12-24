package latencykernel

import (
	"math"
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

func b60PDInputsExp(t *testing.T, tp int, pdBlock string) Inputs {
	t.Helper()
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	body := `kind: Scenario
name: b60-intra-node-pd
model: llama-3.1-8b-instruct
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-fabric]
engine: {kind: vllm}
cluster:
  hardware: b60
  fabric: ib-400g
  nodes: 2
  gpus_per_node: 8
---
kind: Deployment
name: pd
` + pdBlock + `
pools:
  - role: prefill
    nodes: 1
    parallel: {tp: ` + string(rune('0'+tp)) + `, pp: 1, dp: 1}
  - role: decode
    nodes: 1
    parallel: {tp: ` + string(rune('0'+tp)) + `, pp: 1, dp: 1}
`
	r, name := openRepos(t, d, body)
	r.Rules = func(string) enginefacts.EngineRules { return inertRules{} }
	r.DraftModel, r.Lower = noDrafter, lowerTo(2048, 64, 0, func(l *plan.Lowered) {
		l.Plan.Graphs.Decode = plan.LaunchEager
		l.Plan.Graphs.Other = plan.LaunchEager
		l.Plan.Cache.ElementBytes = 2
		l.Plan.WeightFormat = "bf16"
		l.Plan.Batch.Requests = 16
		l.Plan.Batch.Tokens = 2048
		l.Plan.InFlight = 1
		if tp > 1 {
			l.Plan.Collectives.AllReduce = plan.AllReduceXCCL
		}
	})
	in, err := OpenInputs(name, r, 1)
	if err != nil {
		t.Fatal(err)
	}
	return in
}

func b60PDKernelExp(t *testing.T, tp int, pdBlock string) *Kernel {
	t.Helper()
	k, err := New(b60PDInputsExp(t, tp, pdBlock))
	if err != nil {
		t.Fatal(err)
	}
	return k
}

func TestB60NIXLRDMAPDTransferDemand(t *testing.T) {
	kTP1 := b60PDKernelExp(t, 1, "pd_transfer: {connector: NixlConnector}")
	from := kernel.Placement{Node: 0}
	to := kernel.Placement{Node: 0}

	d1 := kTP1.PDTransferDemand(512, from, to)
	if err := d1.Check(); err != nil {
		t.Fatalf("TP1 PDTransferDemand malformed: %v", err)
	}
	if d1.Floor != 20*time.Millisecond {
		t.Fatalf("TP1 Floor = %v, want 20ms", d1.Floor)
	}
	if math.Abs(d1.Links[0].BytesPerSecond-20.0e9) > 1 {
		t.Fatalf("TP1 BytesPerSecond = %.0f, want 2.0e10", d1.Links[0].BytesPerSecond)
	}

	// Inter-node transfer must not inherit the intra-node NIXL RDMA floor.
	inter := kTP1.PDTransferDemand(512, from, kernel.Placement{Node: 1})
	if err := inter.Check(); err != nil {
		t.Fatalf("inter-node PDTransferDemand malformed: %v", err)
	}
	if inter.Floor == 20*time.Millisecond {
		t.Fatalf("inter-node Floor = %v, must not inherit intra-node 20ms floor", inter.Floor)
	}
	if math.Abs(inter.Links[0].BytesPerSecond-kTP1.nicBytesPerSecond) > 1 {
		t.Fatalf("inter-node BytesPerSecond = %.0f, want NIC rate %.0f", inter.Links[0].BytesPerSecond, kTP1.nicBytesPerSecond)
	}

	kTP2 := b60PDKernelExp(t, 2, "pd_transfer: {connector: NixlConnector}")
	d2 := kTP2.PDTransferDemand(512, from, to)
	if err := d2.Check(); err != nil {
		t.Fatalf("TP2 PDTransferDemand malformed: %v", err)
	}
	if d2.Floor != 25*time.Millisecond {
		t.Fatalf("TP2 Floor = %v, want 25ms", d2.Floor)
	}
	if math.Abs(d2.Links[0].BytesPerSecond-10.0e9) > 1 {
		t.Fatalf("TP2 BytesPerSecond = %.0f, want 1.0e10", d2.Links[0].BytesPerSecond)
	}
}

func TestB60NIXLTCPPDTransferDemand(t *testing.T) {
	kTCP := b60PDKernelExp(t, 1, "pd_transfer: {connector: NixlConnector, transport: tcp}")
	d := kTCP.PDTransferDemand(512, kernel.Placement{Node: 0}, kernel.Placement{Node: 0})
	if err := d.Check(); err != nil {
		t.Fatalf("TCP PDTransferDemand malformed: %v", err)
	}
	if math.Abs(d.Links[0].BytesPerSecond-0.15e9) > 1 {
		t.Fatalf("TCP BytesPerSecond = %.0f, want 1.5e8", d.Links[0].BytesPerSecond)
	}
	if d.Floor == 20*time.Millisecond {
		t.Fatalf("TCP Floor = %v, must not use RDMA 20ms floor", d.Floor)
	}
}

func TestB60PDConnectorWhitelistRejection(t *testing.T) {
	for _, conn := range []string{"MultiConnector", "MooncakeConnector"} {
		in := b60PDInputsExp(t, 1, "pd_transfer: {connector: "+conn+"}")
		_, err := New(in)
		if err == nil || !strings.Contains(err.Error(), "supports only NixlConnector") {
			t.Fatalf("connector %q: got err %v, want NixlConnector whitelist error", conn, err)
		}
	}
}
