package server

import (
	"log/slog"
	"time"
)

// Dual-buffer fork (DECISIONS 145): where the time of a cold load goes on Ollama's side (only logging). The llama-server breaks its
// own part down in its "load timing" lines (the fit runs, the model per buffer: allocation, file read, repack, upload; the
// context, the warmup).

// dualbufLoadTiming logs a finished load (with a dualbuf.yaml only: without one the log stays the stock one): from the request
// to the runner's Load (queue, placement, the room on the device and in RAM, the parks of other models) and from the Load to
// the runner answering (the process start and the llama-server load).
func (s *Scheduler) dualbufLoadTiming(req *LlmRequest) {
	if s.dualbuf == nil || s.dualbuf.Config() == nil || req == nil || req.model == nil || req.dualbufArrived.IsZero() || req.dualbufLoadStart.IsZero() {
		return
	}
	now := time.Now()
	slog.Info("dualbuf: load timing", "model", dualbufModelName(req.model),
		"since_request", now.Sub(req.dualbufArrived).Round(time.Millisecond),
		"before_load", req.dualbufLoadStart.Sub(req.dualbufArrived).Round(time.Millisecond),
		"load", now.Sub(req.dualbufLoadStart).Round(time.Millisecond))
}
