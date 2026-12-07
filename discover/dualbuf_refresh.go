package discover

// Dual-buffer fork (DECISIONS 143): the free memory of a card comes from its kernel driver's own count where there is one
// (amdgpu sysfs mem_info_vram_total/used, the card found by its PCI address), read on every refresh: no process is
// started, so the reading is current and quick while models load, park or move. The stock refresh starts llama-server
// processes for it (a GPU runtime each), which ran out of their 3 seconds exactly then, and the scheduler went on with
// the old values. A device without such a count (another driver, another OS) is refreshed the stock way.

import (
	"log/slog"

	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/multimodel"
)

// dualbufCardVRAM is the card's own count (a test replaces it).
var dualbufCardVRAM = multimodel.CardVRAM

// dualbufRefreshFromKernel sets the free memory of every device not updated yet whose card the kernel counts; such a
// device is marked updated. A count whose total does not match the device's is not used (another card at that address).
func dualbufRefreshFromKernel(devices []ml.DeviceInfo, updated []bool) {
	for i := range devices {
		if updated[i] || devices[i].PCIID == "" {
			continue
		}
		total, used, ok := dualbufCardVRAM(devices[i].PCIID)
		if !ok {
			continue
		}
		if devices[i].TotalMemory != 0 && !ml.SimilarDeviceMemory(total, devices[i].TotalMemory) {
			slog.Debug("dualbuf: the kernel's count of the card does not match the device, refreshed the stock way", "gpu", devices[i].ID,
				"library", devices[i].Library, "pci", devices[i].PCIID, "kernel_total", format.HumanBytes2(total), "total", format.HumanBytes2(devices[i].TotalMemory))
			continue
		}
		free := total - min(used, total)
		if devices[i].TotalMemory != 0 {
			free = min(free, devices[i].TotalMemory)
		}
		devices[i].FreeMemory = free
		updated[i] = true
		slog.Debug("dualbuf: free memory by the card's driver", "gpu", devices[i].ID, "library", devices[i].Library, "pci", devices[i].PCIID,
			"free", format.HumanBytes2(free))
	}
}

// dualbufDirsToRefresh are the library directories of the devices still to refresh: a bootstrap pass runs only where it
// can update one (each pass starts a GPU runtime).
func dualbufDirsToRefresh(devices []ml.DeviceInfo, updated []bool, dirs map[string]struct{}) map[string]struct{} {
	need := map[string]struct{}{}
	for i, d := range devices {
		if updated[i] || len(d.LibraryPath) == 0 {
			continue
		}
		dir := d.LibraryPath[len(d.LibraryPath)-1]
		if _, ok := dirs[dir]; ok {
			need[dir] = struct{}{}
		} else {
			// a device found with the base directory only: every directory may refresh it (the stock way)
			return dirs
		}
	}
	return need
}

// dualbufStaleDevices names the devices whose free memory stays the old value.
func dualbufStaleDevices(devices []ml.DeviceInfo, updated []bool) []string {
	var out []string
	for i, d := range devices {
		if !updated[i] {
			out = append(out, d.Library+" "+d.ID+" (free "+format.HumanBytes2(d.FreeMemory)+")")
		}
	}
	return out
}
