# ZIP contents and exclusions

The handoff archive contains the current project source and documentation: root research plans/reports, `src/`, `v4/` experiment code and tests, compact result CSV/JSON/text files, requirements, and the `handoff/` utilities.

It omits `.git/`, Python caches/virtual environments, datasets, checkpoints/model weights, and the generated ZIP itself. The ZIP is intended to give a coding harness the code and context plus scripts to acquire assets later; it is not a self-contained data-and-weights archive. In particular, Phase 3C remains unrun until a verified data source and fixed model manifest are available.
