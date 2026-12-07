package discover

import (
	"context"
	"runtime"
	"testing"

	"github.com/ollama/ollama/ml"
)

// DECISIONS 143: a refresh takes the free memory of a card from its kernel driver's count, without starting a process;
// the devices it cannot read are refreshed the stock way, only from their own library directories
func TestDualbufRefreshFromKernel(t *testing.T) {
	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
		t.Skip("metal never refreshes")
	}
	const gib = uint64(1) << 30
	old := dualbufCardVRAM
	t.Cleanup(func() { dualbufCardVRAM = old })
	dualbufCardVRAM = func(pci string) (uint64, uint64, bool) {
		switch pci {
		case "0000:03:00.0":
			return 16 * gib, 10 * gib, true // 6 GiB free
		case "0000:04:00.0":
			return 4 * gib, 1 * gib, true // another card than the device says (total)
		}
		return 0, 0, false
	}
	devs := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{ID: "0", Library: "ROCm"}, PCIID: "0000:03:00.0", TotalMemory: 16 * gib, FreeMemory: 15 * gib,
			LibraryPath: []string{ml.LibOllamaPath, "/lib/rocm"}},
		{DeviceID: ml.DeviceID{ID: "1", Library: "Vulkan"}, PCIID: "0000:04:00.0", TotalMemory: 8 * gib, FreeMemory: 7 * gib,
			LibraryPath: []string{ml.LibOllamaPath, "/lib/vulkan"}},
		{DeviceID: ml.DeviceID{ID: "2", Library: "Vulkan"}, TotalMemory: 8 * gib, FreeMemory: 5 * gib,
			LibraryPath: []string{ml.LibOllamaPath, "/lib/vulkan"}},
	}
	updated := make([]bool, len(devs))
	dualbufRefreshFromKernel(devs, updated)
	if !updated[0] || devs[0].FreeMemory != 6*gib || updated[1] || devs[1].FreeMemory != 7*gib || updated[2] {
		t.Fatalf("kernel refresh: %v %d %d", updated, devs[0].FreeMemory/gib, devs[1].FreeMemory/gib)
	}
	dirs := map[string]struct{}{"/lib/rocm": {}, "/lib/vulkan": {}}
	if got := dualbufDirsToRefresh(devs, updated, dirs); len(got) != 1 {
		t.Fatalf("dirs to refresh: %v", got)
	} else if _, ok := got["/lib/vulkan"]; !ok {
		t.Fatalf("dirs to refresh: %v", got)
	}
	if got := dualbufStaleDevices(devs, updated); len(got) != 2 {
		t.Fatalf("stale: %v", got)
	}

	// the whole refresh: every device read from the kernel, no process started, the current values come back
	oldDevices, oldDirs, oldBoot := devices, libDirs, bootstrapped
	t.Cleanup(func() { devices, libDirs, bootstrapped = oldDevices, oldDirs, oldBoot })
	devices = []ml.DeviceInfo{devs[0]}
	devices[0].FreeMemory = 15 * gib // an old value
	libDirs = map[string]struct{}{"/lib/rocm": {}}
	bootstrapped = true
	got := GPUDevices(context.Background(), nil)
	if len(got) != 1 || got[0].FreeMemory != 6*gib {
		t.Fatalf("refresh: %+v", got)
	}
}
