package server

import (
	"context"
	"testing"
	"time"

	"github.com/ollama/ollama/ml"
)

// the rule (DECISIONS 135): when another model asks for the card, the idle model there leaves it down its own list with its
// K/V: to the highest lower GPU with room (in-process move), else parked in process; it is unloaded only when neither is
// possible

func TestDualbufLeaveDemotesToALowerGPU(t *testing.T) {
	s, cfg := moveSched(t)
	llama := &moveLlm{canPark: true}
	r := movableRunner(s, cfg, "gpu0", llama)
	r.dualbufLeaveFor.Store(dualbufLeaveRoom)
	if !s.dualbufLeave(context.Background(), r) {
		t.Fatal("the victim leaves")
	}
	if len(llama.moved) != 1 || llama.moved[0].PCIID != testGPU1.PCIID || llama.parked {
		t.Fatalf("moved to %+v parked %v", llama.moved, llama.parked)
	}
	if r.model.Load().dualbuf.placement != "gpu1" || len(r.gpus) != 1 || r.gpus[0] != testGPU1.DeviceID {
		t.Fatalf("on gpu1 now: %s %v", r.model.Load().dualbuf.placement, r.gpus)
	}
	if r.dualbufLeaveFor.Load() != 0 {
		t.Fatal("the reason is used up")
	}
}

func TestDualbufLeaveParksWithoutRoom(t *testing.T) {
	s, cfg := moveSched(t)
	// 7 GiB on gpu0: gpu1 (6 GiB free) has no room for it
	llama := &moveLlm{canPark: true, mockLlm: mockLlm{vramByGPU: map[ml.DeviceID]uint64{testGPU0.DeviceID: 7 << 30}}}
	r := movableRunner(s, cfg, "gpu0", llama)
	r.dualbufLeaveFor.Store(dualbufLeaveRoom)
	if !s.dualbufLeave(context.Background(), r) {
		t.Fatal("the victim leaves")
	}
	if len(llama.moved) != 0 || !llama.parked {
		t.Fatalf("parked in process, not moved: %+v %v", llama.moved, llama.parked)
	}
	if r.model.Load().dualbuf.placement != "gpu0" {
		t.Fatal("parked from gpu0")
	}
}

func TestDualbufLeaveForTheCountParks(t *testing.T) {
	s, cfg := moveSched(t)
	llama := &moveLlm{canPark: true}
	r := movableRunner(s, cfg, "gpu0", llama)
	// OLLAMA_MAX_LOADED_MODELS: another GPU would not lower the count
	r.dualbufLeaveFor.Store(dualbufLeaveCount)
	if !s.dualbufLeave(context.Background(), r) || len(llama.moved) != 0 || !llama.parked {
		t.Fatalf("parked: %+v %v", llama.moved, llama.parked)
	}
}

func TestDualbufLeaveUnloadsOnlyWhenNothingFits(t *testing.T) {
	s, cfg := moveSched(t)
	// no park copies: it cannot move nor park in process; the scheduler expires it
	r := movableRunner(s, cfg, "gpu0", &moveLlm{canPark: false})
	r.dualbufLeaveFor.Store(dualbufLeaveRoom)
	if s.dualbufLeave(context.Background(), r) {
		t.Fatal("nothing fits: expired")
	}
	// the victim for the RAM: not moved, not parked in process (a park keeps the RAM): unloaded
	llama := &moveLlm{canPark: true}
	r2 := movableRunner(s, cfg, "gpu0", llama)
	if s.dualbufLeave(context.Background(), r2) || llama.parked || len(llama.moved) != 0 {
		t.Fatal("a RAM victim is unloaded")
	}
}

// a busy victim does not move: the move is skipped and the park too (it is not idle)
func TestDualbufLeaveBusy(t *testing.T) {
	s, cfg := moveSched(t)
	llama := &moveLlm{canPark: true}
	r := movableRunner(s, cfg, "gpu0", llama)
	r.refCount = 1
	r.dualbufLeaveFor.Store(dualbufLeaveRoom)
	if s.dualbufLeave(context.Background(), r) || len(llama.moved) != 0 || llama.parked {
		t.Fatalf("busy: %+v %v", llama.moved, llama.parked)
	}
}

// a move of a model on its device needs what it holds there now, not also a stale figure of an earlier park
func TestDualbufMoveNeedIsWhatItHolds(t *testing.T) {
	s, cfg := moveSched(t)
	gpu1 := testGPU1
	gpu1.FreeMemory = 2<<30 + 600<<20 // 2 GiB + the 512 MiB reserve fit, the stale 1 GiB of ParkedVRAM on top would not
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return []ml.DeviceInfo{testGPU0, gpu1}
	}
	llama := &moveLlm{canPark: true, mockLlm: mockLlm{vramByGPU: map[ml.DeviceID]uint64{testGPU0.DeviceID: 2 << 30}}}
	r := movableRunner(s, cfg, "gpu0", llama)
	idle := mkRunner(s, cfg, "idle", "gpu1", 0, 0, time.Minute)
	idle.llama = &moveLlm{}
	if v, wait := s.dualbufUnparkFor(context.Background(), requestOn(cfg, "gpu1"), r, false); v != nil || wait || len(llama.moved) != 1 {
		t.Fatalf("it fits: moved at once, no victim: %v %v %v", v, wait, llama.moved)
	}
}

// the free memory of a card is at most what its driver counts free
func TestDualbufCardFree(t *testing.T) {
	s, _ := moveSched(t)
	old := dualbufCardVRAM
	t.Cleanup(func() { dualbufCardVRAM = old })
	dualbufCardVRAM = func(pci string) (uint64, uint64, bool) {
		if pci == testGPU1.PCIID {
			return 8 << 30, 7 << 30, true
		}
		return 0, 0, false
	}
	gpus := []ml.DeviceInfo{testGPU0, testGPU1}
	s.updateFreeSpace(gpus)
	if gpus[0].FreeMemory != testGPU0.FreeMemory || gpus[1].FreeMemory != 1<<30 {
		t.Fatalf("free: %d MiB, %d MiB", gpus[0].FreeMemory>>20, gpus[1].FreeMemory>>20)
	}
	// without a config: unchanged
	plain := &Scheduler{loaded: map[string]*runnerRef{}}
	gpus = []ml.DeviceInfo{testGPU0, testGPU1}
	plain.updateFreeSpace(gpus)
	if gpus[1].FreeMemory != testGPU1.FreeMemory {
		t.Fatal("no config: no change")
	}
}
