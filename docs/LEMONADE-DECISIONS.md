# Lemonade decisions

Lemonade is the closest product to Hive’s local-serving layer: one local
server, many models, an OpenAI-compatible API, and a model/residency manager.
It is useful as a **feature reference**, not as a product template. Hive keeps
its own identity: verification/repair, Splinter memory, role placement, tool
approval, sandboxing, and research evidence.

## Take

| Area | What to adopt | Why |
|---|---|---|
| Model lifecycle | Aliases with failover, `pin`/`unpin`, LRU/eviction, idle unload, update checks, pause/resume downloads, import/export | Table stakes for a shared local server; prerequisite for every modality |
| API compatibility | Ollama (`/api/tags`, `/api/chat`, `/api/ps`) and Anthropic (`/v1/messages`) shims | Multiplies the apps that can connect without changing the core |
| Agent UX | `hive launch claude/codex/opencode/pi/junie`, `hive chat` | Low effort, high perceived value; the provider plumbing exists |
| Benchmarking | First-class `hive bench` with TTFT, prefill, decode, context, backend sweeps | We already measure these; expose them as a product command |
| Packaging | `.deb`/`.rpm`/Docker first; PPA/Snap later | Distribution, not architecture; Linux-first |
| Modalities as adapters | ASR → TTS → image → audio/3D, each a C++ engine behind the Rust control plane | Post-rewrite expansion without rewriting inference |
| Cloud offload | One provider route beside local models, later | Useful fallback; do not build a provider catalog now |
| Embeddable runtime | Portable `hive-daemon` bundle, later | Strategic if Hive becomes a foundation for other apps |

## Do not take

- Windows/macOS/mobile scope now; the maintenance matrix is too expensive.
- A React desktop-app rewrite; Studio is a differentiator.
- NPU/Strix Halo breadth; our big-model AMD niche is more distinctive.
- Telemetry; stay local-first and opt-in.
- Every backend and every modality at once; that turns a product into a
  catalog.
- A full C++ server rewrite; Rust owns the control plane, C++ only for a
  measured >2× engine hotspot.
- Lemonade code wholesale; borrow interfaces and behaviour.

## What remains the moat

Lemonade has no equivalent of the cascade’s verification/repair loop,
Splinter memory, role-based engine placement, tool approvals/audit/cease,
Landlock/seccomp sandboxing, cgroup budgets, zero-downtime swap, signed
plugins/SBOM, or the research/eval record. Those are the reasons to choose
Hive over another local server.

## Decision

Lemonade’s table stakes become the **v0.3 serving-core backlog**; its modality
breadth becomes a later adapter roadmap; its product identity is not our
roadmap.

Order:

1. **Aliases + residency/eviction** — unlocks multi-model use and is a
   prerequisite for ASR/TTS/image.
2. **Ollama + Anthropic compatibility** — highest integration leverage per
   unit of work.
3. **ASR pilot**, then TTS, image, audio/3D.
4. Packaging and production signing/updater run alongside, not after.

See [V0.3-SERVING-CORE.md](V0.3-SERVING-CORE.md) for the concrete first slice.
