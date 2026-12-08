package server

import (
	"bytes"
	"context"
	"log/slog"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/multimodel"
)

// DECISIONS 146: a num_gpu 0 request of a model loaded on its GPU (a list with the CPU on it) parks that runner and runs on
// the CPU there, no reload: the request takes the runner's placement and device list (the fingerprint), and num_gpu 0 is no
// change of its options; the next GPU request unparks it. The path is the real one, from dualbufPrepare.
func TestDualbufNumGPUZeroParksTheLoadedRunner(t *testing.T) {
	var buf bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(old) })

	s, cfg := moveSched(t)
	llama := &moveLlm{canPark: true}
	r := movableRunner(s, cfg, "gpu0", llama)
	lm := r.model.Load()
	lm.dualbuf.launch = cfg.Resolve("big:latest", nil, nil, nil, nil).Launch()
	lm.dualbuf.firstDevice = "gpu0"
	lm.ProjectorPaths = []string{"/m/big.mmproj"}
	noMmap := false
	r.Options.UseMMap = &noMmap // as loaded: an in-process mover maps no file

	m := &Model{ModelPath: lm.ModelPath, ShortName: lm.ShortName, ProjectorPaths: lm.ProjectorPaths}
	opts := api.DefaultOptions()
	opts.NumGPU = 0
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	m2, _, g, err := s.dualbufPrepare(ctx, m, map[string]any{"num_gpu": 0}, nil, &opts)
	if err != nil || g == nil {
		t.Fatalf("prepare: %v", err)
	}
	if g.Device != multimodel.DeviceCPU || !m2.dualbuf.viaParked || m2.dualbuf.placement != "gpu0" {
		t.Fatalf("num_gpu 0: device %q via parked %v placement %q", g.Device, m2.dualbuf.viaParked, m2.dualbuf.placement)
	}
	req := &LlmRequest{ctx: ctx, model: m2, opts: opts, contextShift: true}
	if dualbufFingerprint(m2) != dualbufFingerprint(lm) {
		t.Fatalf("fingerprint: %q vs the runner's %q", dualbufFingerprint(m2), dualbufFingerprint(lm))
	}
	if r.needsReload(ctx, req) {
		t.Fatalf("num_gpu 0 reloads the runner: %s", buf.String())
	}
	if !dualbufNeedsPark(r, req) {
		t.Fatal("the runner parks for the CPU request")
	}
	if v, wait := s.dualbufUnparkFor(ctx, req, r, false); v != nil || wait || !llama.parked {
		t.Fatalf("park: %v %v %v", v, wait, llama.parked)
	}
	if dualbufNeedsChange(r, req) {
		t.Fatal("parked: the CPU request runs on it")
	}

	// the next request without num_gpu: the same runner, unparked
	g.Release()
	opts = api.DefaultOptions()
	m3, _, g3, err := s.dualbufPrepare(ctx, m, nil, nil, &opts)
	if err != nil || g3 == nil {
		t.Fatalf("prepare: %v", err)
	}
	defer g3.Release()
	req3 := &LlmRequest{ctx: ctx, model: m3, opts: opts, contextShift: true}
	if m3.dualbuf.viaParked || r.needsReload(ctx, req3) || !dualbufNeedsUnpark(r, req3) {
		t.Fatalf("GPU request: via parked %v, reload %v, unpark %v", m3.dualbuf.viaParked, r.needsReload(ctx, req3), dualbufNeedsUnpark(r, req3))
	}
	if strings.Contains(buf.String(), "not among the discovered GPUs") || strings.Contains(buf.String(), "loaded again") {
		t.Fatalf("log: %s", buf.String())
	}
}

// DECISIONS 146: a CPU request meant for the model's GPU instance that comes to a load (the instance was unloaded meanwhile)
// loads on the CPU, says so, and has no "not among the discovered GPUs" warning; a reload of it names the reason
func TestDualbufNumGPUZeroInstanceGone(t *testing.T) {
	var buf bytes.Buffer
	old := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(old) })

	_, cfg := moveSched(t)
	req := requestOn(cfg, "gpu0")
	req.model.dualbuf.viaParked = true
	req.opts.NumGPU = 0
	dualbufInstanceGone(req)
	if req.model.dualbuf.viaParked || req.model.dualbuf.placement != multimodel.DeviceCPU || req.opts.NumGPU != 0 {
		t.Fatalf("instance gone: %+v", req.model.dualbuf)
	}
	if !strings.Contains(buf.String(), "the model's GPU instance is gone, the CPU request loads the model on the CPU") {
		t.Fatalf("log: %s", buf.String())
	}

	// a reload of such a request says why
	buf.Reset()
	s, cfg := moveSched(t)
	r := movableRunner(s, cfg, "gpu0", &moveLlm{canPark: true})
	req = requestOn(cfg, "gpu0")
	req.model.dualbuf.viaParked = true
	req.model.ProjectorPaths = []string{"/m/other.mmproj"} // another projector: a reload
	if !r.needsReload(context.Background(), req) || !strings.Contains(buf.String(), "reason=projectors") {
		t.Fatalf("reload reason: %s", buf.String())
	}
}
