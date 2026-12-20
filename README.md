# powergnn: dynamic power from the mapped netlist

`powergnn` predicts the dynamic power of a combinational circuit after
placement and repair, glitches included, from its technology-mapped netlist.
It was developed on the [EPFL combinational benchmarks](https://github.com/lsils/benchmarks)
and on [PULP](https://github.com/pulp-platform) blocks (`common_cells`, the
`cvfpu` FP32 FMA) for the EPFL CS-433 ML4Science project.

The model needs only three inputs: the Yosys/ABC mapped netlist, the Liberty
library and the input stimulus. Feature extraction takes about 0.3 s per
circuit. Placement, STA and power analysis are needed only to produce training
labels.

## Results

All 20 development RTL families are held out once in five family-grouped
folds. Every width, synthesis configuration and workload of a family stays on
the same side of a split. The metric is the typical error factor
`exp(mean |log(predicted / label)|)`, averaged over families: 1.00 is exact,
1.22 is a typical deviation of 22%. Numbers are three-seed ensembles on 326
observations.

| Estimator | Parameters | Mapped netlist | Post-repair netlist + STA (reference) |
|---|---:|---:|---:|
| Cell count × constant | 1 | 1.81 | 2.01 |
| Closed-form activity bracket | 1 | 1.23 | 1.16 |
| Fitted energy table, φ = 0.5 | 237 | **1.22** | 1.16 |
| HOGA | 3.2k | 1.24 | 1.18 |
| Wide HOGA (capacity control) | 5.5k | 1.24 | 1.18 |
| HOGA + path GRU | 5.6k | 1.23 | 1.16 |

- With mapped-netlist inputs, 14–15 of 20 unseen families and about 75% of
  observations are within 25% of the label.
- Using the mapped netlist instead of the post-repair netlist costs about 6%.
  The largest gap is `dec`: repair buffers its high-fanout nets, and the mapped
  netlist does not show those buffers.
- The learned GNN arms do not yet beat the physics-only estimate on unseen
  families. `popcount` (1.81) and `fp32_fma` (1.66) are the hardest families
  because they glitch heavily.
- Model choices were made on these 20 families, so these are development
  estimates. Two PULP families (ECC and Gray codecs, 174 observations) are
  reserved for a final evaluation and are rejected by default.

## Method

For every cell `i` the netlist gives two activity estimates from a bit-parallel
simulation of the stimulus:

- `τ_i`, the zero-delay output toggles per input update. This is a
  glitch-free lower estimate.
- `h_i`, the Najm transition density, limited by the arrival window of the
  cell's active inputs. This is a glitch-inclusive upper estimate. Arrival
  times come from Liberty NLDM tables and fanout pin loads, without placement
  or STA.

Predicted power is

```text
P = r · scale · gain(config) · Σ_i e_i · τ_i^(1-φ_i) · h_i^φ_i  + P_port
e_i = softplus(w) · C_i + softplus(b[type_i])
```

`r` is the input update rate and `C_i` the fanout pin load. `φ_i ∈ (0, 1)`
places each cell between its two activity estimates. A HOGA hop-attention
encoder (three hops) predicts `φ_i` from 22 cell features, and the path arm
adds a GRU over two fanin timing paths. The physical flow adds one buffer per
port bit; `P_port` accounts for them from port activity and fanout load. Every
bracket arm starts exactly at the closed-form estimate (`φ = 0.5`, unit
energies).

Training minimizes the squared log-power error plus a per-cell loss against
transition counts from the label simulation. It uses AdamW for 400 steps of
eight family-balanced graphs, with three seeds.

| Arm | φ |
|---|---|
| `energy_table` | fixed 0.5; energy terms learned |
| `linear_bracket` | logistic-linear in the cell's own features |
| `cells_bracket` | HOGA encoder without neighbour hops |
| `hoga_bracket` | HOGA encoder |
| `hoga_path_bracket` | HOGA encoder + path GRU |
| `hoga_bracket_wide` | HOGA widened to the path arm's parameter count |
| `hoga_bracket_graph_only` | HOGA, graph-level loss only |
| `hoga_no_timing` | no timing input; zero-delay toggles + learned term |
| `hoga_path_count` | no activity anchor; per-cell learned count |

## Install

```bash
pip install -e .          # Python >= 3.10, PyTorch >= 2.1 (CPU is enough)
python -m unittest discover -s tests   # with PYTHONPATH=src:tests if not installed
```

Feature extraction needs Liberty files. The project used the ASAP7 7.5-track
RVT TT NLDM files (`asap7sc7p5t_*_RVT_TT_nldm_*.lib`) from
[ASAP7](https://github.com/The-OpenROAD-Project/asap7). Point `--liberty-dir`
or `POWERGNN_LIBERTY_DIR` at their folder.

## Usage

```bash
# features from mapped netlists (a new output folder)
powergnn build --dataset DATA/development --out runs/mapped --liberty-dir ASAP7/LIB/NLDM
# per-cell transition labels from the label simulation's waveforms (optional)
powergnn labels --features runs/mapped --workers 4
# family-grouped cross-validation, one fold per process
for k in 0 1 2 3 4; do
  powergnn cv --features runs/mapped --fold $k --steps 400 --seeds 433 434 435 \
    --variants energy_table hoga_bracket hoga_path_bracket hoga_bracket_wide
done
powergnn report --features runs/mapped        # cv/summary_table.md
# deliverable models on all development families, then predictions
powergnn train --features runs/mapped --variant hoga_path_bracket
powergnn predict --features runs/mapped --out predictions.csv
```

`--stage repaired` builds the same features from a post-repair netlist and its
STA timing graph (`graph.json`), the reference column above.

### Dataset layout

```text
DATA/manifest.json                 {"samples": [row, ...]}
DATA/<artifact>/original.json      mapped netlist (Yosys write_json, module "circuit")
DATA/<artifact>/tb_sdf.v           stimulus testbench
DATA/<artifact>/simulate.log       settled outputs (optional, checks the simulation)
DATA/<artifact>/repaired.json      post-repair netlist (labels, --stage repaired)
DATA/<artifact>/graph.json         post-repair timing graph (--stage repaired)
DATA/<artifact>/sdf_clean.vcd.gz   delayed waveform (per-cell labels)
```

A row has `artifact`, `design`, `target_W` (= `internal_W + switching_W` in
`power_components`), `recipe_id`, `delay_target_ps`, and for held workloads
`profile`, `updates` and `intervals`. `src/powergnn/families.json` maps design
names to RTL families and lists the reserved families.

### Making netlists and stimulus

`powergnn.synth` normalizes EPFL Verilog (`normalize_epfl`) or PULP
SystemVerilog through yosys-slang (`normalize_systemverilog`). `synthesize`
then maps the design to the library with one of 16 ABC recipes and a delay
target. `powergnn.stimulus.testbench` writes `uniform`, `sparse` (20% of bits
kept) or `held4` (each vector held four intervals) workloads with 512 vectors
by default.

Labels in this project came from a physical flow that is not part of this
package. OpenROAD places and repairs the circuit, adding buffers and resizing
gates. OpenSTA writes an SDF with maximum conditional-arc envelopes and
placement-RC wire delays. Icarus Verilog simulates the timed netlist, and
OpenSTA computes power from the waveform. All samples use ASAP7 RVT TT, 0.7 V
and 25 °C. The labels approximate post-layout power, and their absolute
physical accuracy is not validated.

## Code map

| Module | Contents |
|---|---|
| `liberty.py` | Liberty functions, pin capacitances, NLDM delay tables |
| `netlist.py` | Yosys JSON loading, pre-placement timing graph |
| `stimulus.py` | testbench generation and parsing, input statistics |
| `activity.py` | zero-delay simulation, transition density, timed density |
| `features.py` | feature schema, path suffixes, one observation's tensors |
| `model.py` | `PowerGNN` readout and model arms |
| `data.py` | feature packages, vocabulary, batching, hop propagation |
| `training.py` | model construction, training loop, prediction |
| `evaluation.py` | family folds, metrics, closed-form baselines |
| `labels.py` | per-cell transition counts from VCD waveforms |
| `protocol.py` | family registry, label contract, topology fingerprint |
| `synth.py` | EPFL/PULP normalization and Yosys/ABC mapping |
| `cli.py` | `powergnn` command |

## Third-party code

`src/powergnn/third_party/hoga/model.py` is the unmodified HOGA model from
[cornell-zhang/HOGA](https://github.com/cornell-zhang/HOGA) at commit
`2eb79e9d9af404431200bc771a6102ec167e4bcc`, under its BSD 3-Clause license
(`third_party/hoga/LICENSE`). `PowerGNN` changes the attention softmax to the
key-hop axis, replaces BatchNorm with LayerNorm and drops the unused output
heads. The benchmark RTL is not redistributed here.
