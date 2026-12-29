# Steering or Storing? Hijacking Latent Thoughts to Test How We Interpret Them

Code, result records and figures for the paper.

Latent reasoners such as Coconut and CODI reason in continuous hidden states ("thoughts") instead of text. Interpretability
methods such as distributed alignment search (DAS) find subspaces of these thoughts that seem to hold an intermediate
value, and test them with the same kind of swap that found them. We test them from outside: targeted $L_2$ PGD searches
for a small edit to a thought that produces a chosen answer, and never sees the DAS subspace. The attacks favor the DAS
subspace over controls matched in local readout gain and succeed with smaller edits inside it; whether the subspace also
carries the value into unrelated problems depends on the model.

![Two procedures that never see each other favor the same 16 dimensions](figures/fig02_two_procedures.png)

Models: GPT-2 Coconut, CODI-GPT-2, Llama-3.2-1B Coconut and CODI-GPT-2 + SIM-CoT, on GSM8K arithmetic word problems.

## Contents

| Path | Contents |
|---|---|
| `figures/` | The ten figures of the paper (`fig01` ... `fig10`) |
| `experiments/latent_attacks/` | One folder per experiment (`README.md`, `run.sh`, `run_*.py`, `analyze_*.py`), the shared attack engine (`attack_engine/`), forward-pass utilities (`forward_utils/`), two small shared modules (`gpt2_das_basis/`, `number_lexicon/`) and the figure and table generators (`paper/`) |
| `experiments/` | Preparatory steps: `input_edits/` (first-step and later-step edits), `gpt2_coconut_das/` (the GPT-2 Coconut DAS subspace), `reference_predictions/`, `thought_swap/`; model loaders (`common/`) |
| `results/` | Result records, in folders named after the experiments: per-question records (`*.jsonl`), summaries (`summary.json`, `RESULTS.md`), stored attack vectors (`*.npz`) and subspace bases (`*.pt`) |
| `coconut/` | The official Coconut code (git submodule) |

Each experiment folder has a `README.md` with what it measures, the models, where it appears in the paper and its run
command; its registered hypotheses, estimates and tests are in `results/<experiment>/RESULTS.md` or, for a few
experiments, in the folder's own `results/RESULTS.md`.

## Setup

```bash
git clone --recurse-submodules <repository URL>
pip install -r requirements.txt        # Python 3.12
```

In a ZIP archive or a mirror without git history the `coconut/` folder is empty; fill it with

```bash
git clone https://github.com/facebookresearch/coconut coconut && git -C coconut checkout 27273cb
```

The figures, the tables and the analyses do not need it, except the analyses of `das_seeds_and_scrambled` and
`reference_predictions`, which read the GSM8K-Aug files (see Data).

**Data.** GSM8K-Aug, prepared with the official Coconut script:

```bash
cd coconut && bash preprocessing/gsm_icot.bash    # writes data/gsm_{train,valid,test}.json
```

The input edits and the DAS training pairs are included (`experiments/input_edits/data/`, `experiments/gpt2_coconut_das/data/`).

**Checkpoints** (public; needed only to re-run experiments, not to regenerate figures and tables):

| Model | Hugging Face | Location expected by the code |
|---|---|---|
| GPT-2 Coconut | `connordilgren/gpt2-gsm8k-coconut`, `checkpoint_33` | `coconut/checkpoints/finetuned-with-gsm/connordilgren-gpt2-gsm8k-coconut/checkpoint_33` |
| Llama-3.2-1B Coconut | `connordilgren/llama32-1b-gsm8k-coconut`, `checkpoint_10` | `experiments/checkpoints/llama32-1b-gsm8k-coconut/checkpoint_10` |
| Llama-3.2-1B config and tokenizer | `unsloth/Llama-3.2-1B-Instruct` (config and tokenizer files) | `experiments/checkpoints/llama32-1b-base/` |
| CODI-GPT-2 | `zen-E/CODI-gpt2`, `pytorch_model.bin` | `experiments/checkpoints/codi-gpt2/pytorch_model.bin` |
| CODI-GPT-2 + SIM-CoT | `internlm/SIM_COT-GPT2-CODI` | `experiments/checkpoints/simcot-gpt2-codi/` |

## Reproducing the paper

**Figures and tables from the stored records** (CPU, about a minute; neither the `coconut/` submodule nor a checkpoint
is needed):

```bash
bash experiments/latent_attacks/paper/reproduce.sh
```

This writes the ten figures to `figures/` and the three appendix comparison tables to
`experiments/latent_attacks/paper/tables/comparison_tables.tex`, and prints the counts quoted in Sec. 3 and App. B. The
regenerated figures are pixel-identical to the paper's, and the tables are identical to the paper's.

**Analyses from the stored per-question records** (CPU): the `analyze*.py` script of each experiment recomputes its
tests (one-sided Wilcoxon on question-level differences pooled over the test and validation splits, Holm correction,
bootstrap intervals) and rewrites `summary.json` and `RESULTS.md` in its records folder.

**Re-running an experiment** (the folder's `README.md` says whether it uses a GPU):

```bash
bash experiments/latent_attacks/attack_derived_subspace/run.sh      # PY selects the interpreter, GPU the device
```

Order of dependencies (folders under `experiments/latent_attacks/` unless noted):

1. `experiments/reference_predictions`, `experiments/input_edits`.
2. DAS subspaces: `experiments/gpt2_coconut_das` (GPT-2 Coconut), `codi_das_and_attacks`, `llama_das_and_attacks`, `simcot_pipeline`.
3. Attacks: `gpt2_coconut_attacks` (analysed in `attack_energy_in_das`), `codi_das_and_attacks`, `llama_das_and_attacks`;
   then `stored_attacks`, which collects the attack vectors used below.
4. Routes and matched controls: `restricted_routes` (also writes the `readout_jacobian` bases), `matched_controls`; then
   `rank_ladder`, `matching_tolerance`, `variance_subspaces`, `search_effort`, `llama_routes`, `logit_lens_controls`.
5. Value tests: `das_seeds_and_scrambled`, `scrambled_target_das`, `attack_derived_subspace`, `cross_problem_transplant`,
   `simcot_pipeline`, `simcot_interchange`, `medication_transplant`, `later_step_attack_subspace`.
6. Further analyses: `random_perturbations`, `stored_record_checks`, `value_swap_in_attacks`, `llama_window_das`,
   `llama_heldout_interchange`; `gcg_prompt_attacks` then `prompt_attacks_in_das`; `experiments/thought_swap`.

Experiments ran on CPUs and NVIDIA RTX 6000 Ada GPUs (48 GB), one GPU per GPU-based run.

## From the paper to the code

Folders are under `experiments/latent_attacks/` (code) and `results/` (records), except those marked `experiments/`.

### Figures

| Figure | File | Experiments | Generator (`paper/figures/`) |
|---|---|---|---|
| 1 | `fig01_relay_example.pdf` | `restricted_routes` | `fig01_relay_example.py` |
| 2 | `fig02_two_procedures.pdf` | `matched_controls` | `fig02_two_procedures.py` |
| 3 | `fig03_energy_shares.pdf` | `matched_controls` | `fig03_energy_shares.py` |
| 4 | `fig04_restricted_search.pdf` | `restricted_routes`, `matched_controls`, `llama_routes` | `fig04_restricted_search.py` |
| 5 | `fig05_attack_derived_interchange.pdf` | `attack_derived_subspace`, `simcot_pipeline`, `simcot_interchange` | `fig05_attack_derived_interchange.py` |
| 6 | `fig06_medication_transplant.pdf` | `medication_transplant` | `fig06_medication_transplant.py` |
| 7 | `fig07_scrambling.pdf` | `das_seeds_and_scrambled`, `scrambled_target_das` | `fig07_scrambling.py` |
| 8 | `fig08_all_routes.pdf` | `restricted_routes`, `matched_controls`, `llama_routes` | `fig08_all_routes.py` |
| 9 | `fig09_scrambling_curves.pdf` | `das_seeds_and_scrambled`, `scrambled_target_das` | `fig09_scrambling_curves.py` |
| 10 | `fig10_transplant_rates.pdf` | `cross_problem_transplant`, `simcot_pipeline` | `fig10_transplant_rates.py` |

`figure_data.py` writes the figure data (`paper/figures/data/*.json`) from the records; `reproduce.sh` runs every step.

### Tables

| Table | Experiments |
|---|---|
| Models and data (App. A) | `experiments/gpt2_coconut_das`, `codi_das_and_attacks`, `llama_das_and_attacks`, `llama_heldout_interchange`, `experiments/thought_swap` |
| Matching tolerance (App. B) | `matching_tolerance` |
| Comparisons the paper relies on (App. C, three tables) | `paper/tables/make_comparison_tables.py`, from the records of the experiments in Sections 3-5 |
| Routes (App. D.1) | `restricted_routes`, `llama_routes`, `stored_record_checks` |
| Interchange through each subspace (App. D.3) | `attack_derived_subspace`, `simcot_pipeline`, `simcot_interchange` |

### Results stated in the text

| Result | Section | Experiment |
|---|---|---|
| Random edits of norm 0.3 change the answer in at most 2% of draws | Setup, App. A | `random_perturbations` |
| Concentration beyond matched controls; later-step targets | Sec. 3 | `matched_controls` |
| Positive excess on 66 of 67, 59 of 60 and 38 of 42 questions | Sec. 3 | `matched_controls` (`paper/section3_numbers.py`) |
| Stricter matching tolerances | Sec. 3, App. B | `matching_tolerance` |
| Retrained seeds; fully scrambled targets in GPT-2 Coconut | Sec. 3, App. D.2 | `das_seeds_and_scrambled` |
| Controls matched in number-logit gain | Sec. 3, App. B | `logit_lens_controls` |
| Target-margin gradient at zero edit against the final edits, three models | Sec. 3, App. B | `logit_lens_controls` (`paper/section3_numbers.py`) |
| Preference at DAS ranks 1, 4, 16 and 64 | App. A | `rank_ladder` |
| Principal axes and value-change axes | Sec. 3, App. B | `variance_subspaces` |
| Restricted searches, paired budgets, more search steps | Sec. 4, App. D.1 | `restricted_routes`, `matched_controls`, `search_effort`, `llama_routes` |
| Llama questions excluded by the matching rules | App. B | `stored_record_checks` |
| Attack-derived subspace | Sec. 5, App. D.3 | `attack_derived_subspace`, `simcot_pipeline`, `simcot_interchange` |
| Attack-derived subspace from later-step attacks | Sec. 5, App. D.3 | `later_step_attack_subspace` |
| Cross-problem transplants | Sec. 5, App. D.5 | `cross_problem_transplant`, `simcot_pipeline`, `medication_transplant` |
| Scrambled-target DAS in three models | Sec. 5, App. D.2 | `scrambled_target_das` |
| What the attack vectors carry | App. D.4 | `attack_energy_in_das`, `value_swap_in_attacks` |
| Llama interchange over thoughts 1-2 | App. A | `llama_window_das` |
| GPT-2 Coconut position and rank | App. A | `experiments/gpt2_coconut_das` |
| Llama held-out interchange accuracy | App. A | `llama_heldout_interchange` |
| Prompt-level (GCG) attacks | App. D.6 | `gcg_prompt_attacks`, `prompt_attacks_in_das` |
| Thought swap | Setup, App. A | `experiments/thought_swap` |

### Labels inside the records

Model labels: `C21`/`gpt2` = GPT-2 Coconut (thought 2), `A2`/`codi` = CODI-GPT-2 (thought 5), `L1`/`llama` =
Llama-3.2-1B Coconut (thought 1), `S1`/`simcot` = CODI-GPT-2 + SIM-CoT (thought 1); first-step edits are `E1`,
later-step edits `E2`. Hypothesis labels and report titles use each experiment's registration number
(not consecutive):

| Number | Experiment | Number | Experiment |
|---|---|---|---|
| Exp 3 | `reference_predictions` | C41 | `stored_record_checks` |
| Exp 14 | `input_edits` | C42 | `llama_window_das` |
| Exp 22 | `gpt2_coconut_das` | C43 | `prompt_attacks_in_das` |
| Exp 37 | `thought_swap` | C44, C44B | `scrambled_target_das` |
| C1 | `gpt2_coconut_attacks` | C46 | `matching_tolerance` |
| C4 | `gcg_prompt_attacks` | C47 | `variance_subspaces` |
| C5 | `random_perturbations` | C48 | `attack_derived_subspace` |
| C21 | `attack_energy_in_das` | C49 | `cross_problem_transplant` |
| C23 | `codi_das_and_attacks` | C50 | `simcot_pipeline` |
| C26 | `value_swap_in_attacks` | C51 | `search_effort` |
| C27 | `llama_das_and_attacks` | C52 | `simcot_interchange` |
| C31 | `readout_jacobian` | C53 | `llama_routes` |
| C32 | `restricted_routes` | C54 | `llama_heldout_interchange` |
| C34 (pilot), C34X (main) | `matched_controls` | C55 | `logit_lens_controls` |
| C37 | `rank_ladder` | C57 | `medication_transplant` |
| C40 | `das_seeds_and_scrambled` | C59 | `later_step_attack_subspace` |

In the records, "code" and "value code" name the DAS subspace, `jtop` the max-gain route, `gm` the matched controls and
`perp` the complement. `RESULTS.md` grades each hypothesis by its pooled p before Holm correction and by the signs of
the two split means: STRONG (p < 0.01, both signs as predicted), SUPPORTED (p < 0.05, both), PARTIAL (p < 0.05, or
p < 0.15 with both), NOT SUPPORTED, REVERSED (p < 0.05 in the opposite direction).

## Not included

Model checkpoints and the GSM8K-Aug files (both public, see Setup), and large intermediate files that the scripts
write again (clean thoughts of `reference_predictions` and `input_edits`, training thoughts of `gpt2_coconut_das`).

## License

MIT, see [LICENSE](LICENSE). The GSM8K and GSM8K-Aug questions and the code adapted from Coconut keep their original MIT
licenses, see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
