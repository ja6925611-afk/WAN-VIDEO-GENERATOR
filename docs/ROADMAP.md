# Development roadmap

## Milestone 1 — API foundation
- [x] Repository scope and safety rules
- [x] Minimal FastAPI health endpoint
- [x] Honest runtime capability endpoint
- [ ] Execute automated tests in CI

## Milestone 2 — Wan 2.2 engine
- [ ] Review the official upstream code and model license/terms
- [ ] Implement an isolated Wan 2.2 TI2V-5B adapter
- [ ] Add explicit T2V and I2V request validation
- [ ] Detect VRAM, RAM, CUDA, and supported execution modes
- [ ] Fail clearly when hardware or model files are insufficient
- [ ] Run a real short generation and verify MP4 with ffprobe

## Milestone 3 — durable jobs and media
- [ ] Persistent job records and status transitions
- [ ] Per-job logs and output directories
- [ ] Safe cancellation and restart recovery without duplicate execution
- [ ] Media validation and downloadable results

## Milestone 4 — user interface
- [ ] Arabic RTL and English UI
- [ ] T2V and I2V forms, progress, history, and results
- [ ] Accessible mobile layout

## Acceptance criteria
A milestone is not complete until its tests pass. The generation milestone requires a real MP4 created by Wan 2.2, with model identity and runtime configuration recorded and the file validated by FFmpeg/ffprobe. A mocked response does not qualify.
