# Experiments

Each directory is one system; each `.xtl` program in it is one
experiment, deterministic from its seeds, whose whole output is
recorded by reg-rs in the directory's `baselines/`. The numbers in
[docs/experiments.md](../docs/experiments.md) are copied from those
recorded outputs, and `just test-experiments` checks that the programs
still produce them.

| Program | What |
| ------- | ---- |
| [`gas/main.xtl`](gas/main.xtl) | RET against the baselines on a gas of 6 particles: closure, rollout, probes for temperature, momentum, wall impulse and density |
| [`gas/sensitivity.xtl`](gas/sensitivity.xtl) | the gas's RET with K 4, 8 and 16, without the EMA teacher, with another seed, and on squared states |
| [`chain/main.xtl`](chain/main.xtl) | RET against the baselines on a chain of 4 oscillators: closure, rollout, probes for the mode energies, the total energy and a displacement |
| [`chain/sensitivity.xtl`](chain/sensitivity.xtl) | the chain's RET with K 2, 4 and 8, without the EMA teacher, with another seed, and on pairwise products |
| [`gas/rollouts.xtl`](gas/rollouts.xtl), [`chain/rollouts.xtl`](chain/rollouts.xtl) | every representation's closure predictor rolled out to every horizon (29 on the gas, 39 on the chain) beside no change, and the first horizon below no change and below 0; `ret systems --horizons` prints the same lines |
| [`gas/field.xtl`](gas/field.xtl), [`chain/field.xtl`](chain/field.xtl) | the dynamics each representation's closure predictor defines: its Jacobian's spectral radius at 24 test states, its field against the steps taken, fixed points by damped Newton and their kinds; on the chain, the raw states' Jacobian against the propagator; `ret systems --geometry` prints the same lines |
| [`gas/probes.xtl`](gas/probes.xtl), [`chain/probes.xtl`](chain/probes.xtl) | every probe of the main and sensitivity programs again, with the ridge fixed (as recorded) and chosen on validation trajectories |
| [`collisions/`](collisions/README.md) | RET against the baselines on 16 colliding disks and the same gas without collisions, larger than the first experiment: written by Tier A, run by Tier B (`ret sweep`), recorded in runs/collisions/ |
| [`mlp-encoder/`](mlp-encoder/README.md) | RET with the MLP encoder (a hidden layer before the depth-0 encoder) on the first gas, the colliding disks and their control: can an encoder that can compute squares carry temperature? Run by Tier B, recorded in runs/mlp-encoder/ |
| [`attention-encoder/`](attention-encoder/README.md) | RET with the paper's encoder (one causal transformer layer, 4 heads) on the same three systems: does any finding change? Run by Tier B, recorded in runs/attention-encoder/ |
| [`long-rollouts/`](long-rollouts/README.md) | closure over many steps: every horizon beside no change, on the first gas, the chain with 100 trajectories, the colliding disks and their control (RET with the depth-0 and attention encoders, every baseline), and Pythia-160M's trained predictors to 64 steps on the planted and 250 held-out stories. Run by Tier B, recorded in runs/long-rollouts/ |
| [`vector-field/`](vector-field/README.md) | the dynamics each trained predictor defines: its Jacobian's spectral radius, its field along trajectories, fixed points by damped Newton and their kinds; on the first gas, the chain with 100 trajectories (the raw states' Jacobian against the chain's propagator), the colliding disks and their control, and Pythia-160M's two checkpoints on the planted and 250 held-out stories. Tier A at a small size (gas/field.xtl, chain/field.xtl), Tier B equal to it; recorded in runs/vector-field/ |
| [`probes/`](probes/README.md) | probes with the ridge chosen on validation trajectories: the first experiment's gas and chain with 100 trajectories and the colliding disks and their control, at two split seeds. Data by Tier A, run by Tier B, recorded in runs/probes/ |
| [`supervision/`](supervision/README.md) | supervised RET (the paper's Eq. 5) against unsupervised RET and the raw states' probes on rotators labeled by the way they turn, a label no single state shows: balanced accuracy by relative position on held-out trajectories, seeds 42 to 44. Data by Tier A, run by Tier B (`ret supervise`), recorded in runs/supervision/ |
| [`supervision-scale/`](supervision-scale/README.md) | the same comparison at training sizes 128 to 8192 rotators against one test set of 1024, each model trained on minibatches of 64 (the paper's way): does supervised RET carry the label once it has the paper's amounts of data? Data by Tier A, run by Tier B (`ret supervise-scale`), recorded in runs/supervision-scale/ |
| [`coding/`](coding/README.md) | whether Qwen2.5-14B-Instruct's X_eTaL programs parse, type-check, run and pass their tests, predicted from its layer-23 states early in each response by RET (the paper's configuration) and by probes on the raw states; an extension of the paper. Generated and run by Tier B on Metal, recorded in runs/coding/ (only counts and scores) |

```bash
just experiment gas main       # run one and show its output (about 2.5 minutes)
just test-experiments          # check every recorded output (several minutes)
just bless-experiments gas     # record new outputs (review the diff!; each program runs twice)
```

The same experiment runs natively, Tier B on the trajectories Tier A
writes, with every random draw as Tier A's: in f64 on the CPU it prints
the same table in under a second (`crates/ret-cli/tests/systems.rs`
checks the gas's line for line and the chain's columns):

```bash
just systems fixtures/chain --preset chain --targets mode_energies
```

They are kept small because X_eTaL's matrix product is slow (ask X1 in
[docs/xetal-asks.md](../docs/xetal-asks.md)), and they are not part of
the default gate.
