package server

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/ml"
)

// DECISIONS 143: the RAM plan of a load that keeps park copies counts them (the part on the device has a pinned host copy
// too); a first load of such a model was planned some GiB short, and an idle model stayed that had to go
func TestDualbufRoomCountsParkCopies(t *testing.T) {
	const gib = uint64(1) << 30
	s := dualbufTestScheduler(t, `
default:
  keep_alive: 5m
devices:
  gpu0: { backend: rocm, match: "aa:00.0", max_running: 1 }
  cpu:  { backend: cpu, max_running: 1, reserve_mib: 0 }
`)
	cfg := s.dualbuf.Config()
	path := filepath.Join(t.TempDir(), "model.gguf")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(int64(4 * gib)); err != nil {
		t.Fatal(err)
	}
	f.Close()
	// the free RAM the plan sees: 3 GiB; the device has 3 GiB free, so 1 GiB of the 4 GiB model (+1 GiB) goes to the RAM
	t.Setenv("OLLAMA_DUALBUF_RAM_FREE_MIB", "3072")
	gpus := []ml.DeviceInfo{{FreeMemory: 3 * gib}}

	for _, tc := range []struct {
		name  string
		tiers []string
		evict bool
	}{
		{"park copies (two tiers)", []string{"gpu0", "cpu"}, true}, // 2 GiB + 3 GiB of copies > 3 GiB
		{"no park copies (one tier)", []string{"gpu0"}, false},     // 2 GiB fits
	} {
		t.Run(tc.name, func(t *testing.T) {
			s.loaded = map[string]*runnerRef{}
			idle := mkRunner(s, cfg, "other:latest", "gpu0", 1, 0, time.Minute)
			idle.totalSize = 10 * gib
			req := &LlmRequest{ctx: context.Background(), model: &Model{ModelPath: path, ShortName: "m:latest",
				dualbuf: &dualbufLoad{cfg: cfg, placement: "gpu0", tiers: tc.tiers}}}
			if got := req.model.dualbuf.keepsParkCopies(); got != tc.evict {
				t.Fatalf("keepsParkCopies %v", got)
			}
			if got := s.dualbufRoom(req, ml.SystemInfo{}, gpus); got != tc.evict || (req.dualbufVictim == idle) != tc.evict {
				t.Fatalf("room: evict %v, victim %v", got, req.dualbufVictim)
			}
		})
	}
}
