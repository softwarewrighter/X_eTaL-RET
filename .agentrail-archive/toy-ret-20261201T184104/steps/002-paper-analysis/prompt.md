Saga 1 step 2 (toy-ret): paper-analysis. Host: either.

docs/research.txt is a secondhand summary and is NOT normative. Read the primary sources and record what they actually say:

- The paper: arXiv 2605.09294, latest revision (2026-10-31, "Understanding, Predicting, and Steering LLM Behavior via Representational Effective Theory", Ustaomeroglu and Qu). Use the HTML version if the PDF is too large.
- The authors' MIT reference implementation and project site (linked from the paper), and the sycophancy dataset.

Write docs/paper-analysis.md: the problem and claims; the encoder (architecture, depth, width, macrostate dimension, context length), predictor, target encoder and EMA schedule, loss (L1? horizon? multi-step?), any anti-collapse terms, optimizer and hyperparameters; backbones and the layer used for each; datasets and splits; metrics and the headline numbers to replicate (for Pythia-160M especially); clustering (is it really 64 clusters into 12 groups?); the probing setup; the steering procedure exactly (objective, which hidden state, step size, when applied) and the summation case study. Cite sections/files. List where research.txt was wrong or unverified.

Write docs/mathematics.md: every equation in ASCII; then Tier A's model (plan R4: leaky-integrator encoder, MLP predictor, EMA, L1 with stop-gradient) with its forward pass and the hand-derived gradients for every parameter (the subgradient of |x| at 0 stated), which steps 4-5 implement and test.

Then correct docs/plan.md (decisions, Saga 2 steps, the catalog) where the paper differs, saying what changed and why. If the paper makes R4's simplification misleading (for example the paper's closure depends on attention), say so and propose the alternative to the user rather than silently changing scope. Docs ASCII-only, American spellings. Commit with .agentrail, complete, push.
