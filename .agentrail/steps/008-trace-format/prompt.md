Saga 1 step 8 (toy-ret): trace-format. Host: either.

The trace contract shared by Tier A, the browser (Saga 3) and Tier B (Saga 2), plan R12.

- docs/trace-format.md: one trajectory = hidden states of one or more layers as [T, D] per layer plus metadata (model id, weight revision, precision, layer indices, prompt, generated token ids and text pieces, positions, attention mask, seed, sampling parameters, behavioral outcome labels, producer and version). Native storage: sharded safetensors (tensor naming scheme, dtype, shard size) with a JSONL index, memory-mappable; a separate macrostate file for an encoder's output, linked to its encoder checkpoint. A version field and the rules for adding fields.
- The X_eTaL text form for small traces (choose with evidence: X_eTaL's xtln data notation if available at the pinned commit, else plain numeric text that X_eTaL reads with its built-ins); a Trace library (alias tr:) to write and read it, round-trip tested, with validation errors naming the problem.
- Export the synthetic runs of step 7 as traces (small, committed fixtures under fixtures/) so Saga 2 can test parity and Saga 3 can replay them.
- Storage arithmetic in the doc (S = N x T x D x B, the research's 39 GiB example recomputed).

Pages, CHANGES. Commit with .agentrail, complete, push.
