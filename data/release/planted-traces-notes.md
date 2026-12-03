The planted-scene traces of X_eTaL-RET's replication of the RET paper
(arXiv 2605.09294) on Pythia-160M: the paper's six abrupt-change
stories and this project's six planted-scene prompts, as Pythia-160M's
layer-6 hidden states (768-d, f16) and as the macrostates (128-d) of
two RET encoders trained here by the paper's recipe, the paper's
one-layer transformer encoder and a depth-0 ablation.

On these stories the paper's encoder gives a boundary contrast of
0.621 (the paper: 0.643), the raw hidden states 0.082 and the depth-0
encoder 0.154 (docs/experiments.md section 2).

`planted-traces.tar.gz` (2.7 MB) holds the traces, the stories' token ids and
scene boundaries, a README (contents, format, how to read them,
licenses), the licenses and SHA256SUMS. It is built by
`just release-traces` (scripts/release-traces.sh); its SHA-256 is in
data/manifests/release-planted-traces.json. Traces of Pile text are not
published (the Pile's license is mixed).
