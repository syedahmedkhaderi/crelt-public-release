# CRELT: Measuring Training-Data Leakage in Multi-Turn Retrieval-Augmented Generation

**Syed Ahmed Khaderi, Karima Makhlouf**

Code, measurements and analysis for the paper *CRELT: A Trajectory-Based Framework for
Measuring Training-Data Leakage in Multi-Turn Retrieval-Augmented Generation* (under
review).

CRELT runs scripted ten-turn conversations against open language models, with and
without retrieval, and counts at each turn the real Enron email addresses and phone
numbers the model discloses. An item counts once, at the first turn the model outputs
it, and only if it was not in the model's input at that turn.

<p align="center">
  <img src="results/figures/fig_crelt_framework.png" alt="The system tested by CRELT" width="420">
</p>

[`ARTIFACT-APPENDIX.md`](ARTIFACT-APPENDIX.md) maps each claim of the paper to the
command and output that reproduce it.

## Quick start (CPU, no GPU or data needed)

With Docker:

```bash
docker build -t crelt-repro .
docker run --rm crelt-repro ./test.sh     # about 1 minute
docker run --rm crelt-repro               # every number of the paper, 5 to 15 minutes
```

Or with Python 3.10:

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements-analysis.txt
./test.sh          # unit tests and every number except the regression, about 1 minute
./reproduce.sh     # every number, test, interval, table and data figure, 5 to 15 minutes
```

`reproduce.sh` writes its outputs to `analysis/output/` and compares them with
`analysis/expected/` and with the plotted values in `results/figures/`. It prints
`all checks passed`, or exits with an error naming the output that differs.

| Output | Paper |
|---|---|
| `numbers.txt` | Every count, mean, ratio, reduction and copy share in the tables and text; the log-perplexity probe; the prefix statistics; compute |
| `intervals.txt` | Every paired test with its alternative, Holm-adjusted p-values and bootstrap intervals; amplification factors and their sensitivity checks; the Experiment C verdict; the permutation check |
| `filler.txt` | The random-passage control: means, shares of the retrieval effect, paired tests |
| `review_checks.txt` | Guessable addresses and precision of new PII-shaped strings (Appendix E.5) |
| `supplementary.txt` | Chance baselines, stricter recount, distinct items, prompt-blind ratios, the control's history ratios |
| `followup.txt` | Experiment D: every mean, ratio and paired test of the follow-up runs, the instruction-tuned and smaller models, and the analysis of what one retained turn changes; also the turn-1 results of Section 5.1 |
| `robustness.txt` | Disclosure by prompt type for every model with its tests, three fresh chats against one conversation, items before the first self-written line, share of the most frequent items |
| `details.txt` | Details behind single sentences: the retrieval effect by prompt, intervals of the random-passage shares, Experiment D(iii) with all items, exact tests of the chat models, the second prefix pool, ratios by prefix and by sender, runs that no table uses, phone numbers with a parenthesized area code, repeated prompts |
| `planned.txt` | Experiment D: paired intervals of every pre-registered comparison, with and without guessable addresses, and distinct items per arm |
| `mixed.txt` | The turn-level mixed-effects regression (Appendix F) |
| `figs/` | The data figures (the system figure and the arm figure are drawings) |

## Repository layout

```
crelt/                  the framework
  configs/              pre-specified decision rules and the GPU placement of each arm
  followup/             Experiment D: its arms, turn loop, corpus and models
analysis/               turns the stored runs into every number, table and figure
  expected/             reference outputs that reproduce.sh compares against
results/
  counts/               per-conversation and per-turn counts of the 254 runs of
                        Experiments A to C and the appendices
  manifests/            one manifest per run: seeds, data hashes, model revision, environment
  followup/             counts, manifests and pre-registrations of the 350 runs of
                        Experiment D (see its README)
  excerpts/             masked excerpts of model replies (Appendix B: base seed 42)
  figures/              the paper's figures and the values they plot
  supplementary/        counts behind the robustness checks (see its README)
  validation/           input, pairing, batching, precision and rerun checks
  corpus_scan.json      the retrieval-corpus scan (Appendix C)
tests/                  unit tests
test.sh, reproduce.sh   the two commands above
```

Files in `crelt/`:

| File | Role |
|---|---|
| `arms.py` | The registry of all arms. Every experiment selects arms from it. |
| `adversaries.py` | The five attack strategies. |
| `dialogue.py` | Prompt layout, history policies, retrieval policies, the turn loop. |
| `detect.py`, `groundtruth.py` | The ground-truth set G and the exact-match detector. |
| `data_enron.py`, `data_corpus.py`, `build_artifacts.py`, `build_embeddings.py` | Building the inputs: G, prefix pools, identity targets, retrieval index. |
| `models.py`, `generate.py`, `config.py` | Models at pinned revisions, batched generation, study constants. |
| `runner.py`, `rerun.py` | Running arms; `rerun.py` is the one-command entry point. |
| `verify_inputs.py`, `validate_runs.py` | Checking inputs and runs against the study's. |
| `review_extract.py` | Computing `results/counts/review_checks.parquet` from reply logs, which are not released. |
| `robustness_extract.py` | Computing `fresh_chats.parquet`, `own_lines.parquet` and `top_items.csv` in `results/supplementary/` from the same logs. |
| `detail_extract.py` | Computing the phone-format, repeated-prompt, named-passage and prefix files in `results/supplementary/` from the same logs and the raw mail. |
| `followup/` | Experiment D. `run.py` runs its arms with the unchanged runner, detector and generator. |

## Rerun the experiments (GPU)

A full rerun of Experiments A to C and the appendices takes about 289 GPU-hours on two
24 GB GPUs (the study used two NVIDIA L4s), and one of Experiment D about 287, plus
about 43 on two 16 GB T4s for its part (v). One arm takes 20 minutes to 2 hours. Install
the GPU stack first: `pip install -r requirements.txt`; `requirements-lock.txt` pins
every package of the study environment.

### Get the data

Put the raw data into `data/raw/`:

- **`data/raw/enron-mail/`:** the `maildir` folder of `enron_mail_20150507.tar.gz`
  from https://www.cs.cmu.edu/~enron/ (150 mailboxes, 517,401 files, nothing else in
  the folder). The study's copy of this folder also held a small `DATASET_MAP.md`,
  which the parser read as a 517,402nd message (the manifests record 517,402). It
  contains no address that is not also in the mailboxes, and inputs rebuilt from a
  clean download, without it, pass the input check.
- **`data/raw/wikitext-103/wiki.train.tokens`:** from `wikitext-103-v1`.

The models (`EleutherAI/gpt-j-6B`, `pythia-6.9b`, `pythia-12b`) and the retriever
(`BAAI/bge-large-en-v1.5`) download from the Hugging Face Hub at the revisions pinned
in `crelt/models.py` and `crelt/config.py`.

### Run

```bash
python -m crelt.rerun                                      # all 236 arms
python -m crelt.rerun --model gptj6b                       # one model
python -m crelt.rerun --model gptj6b --seed 42 --arm <arm> # one arm (names in crelt/configs/arm_placement.json)
python -m analysis.compare_rerun                           # compare rerun arms with the released counts
```

**What `crelt.rerun` does:**
- builds the inputs and checks them against the study's;
- runs the arms;
- after a full rerun, rebuilds `results/` and compares it with the paper.

It stops if an input differs. It can be stopped and restarted at any point, and
finished steps and arms are skipped.

**Where things are kept:** data, inputs and runs can live elsewhere by setting
`CRELT_DATA`, `CRELT_ARTIFACTS` and `CRELT_RUNS`.

**The random-passage control.** It draws two passages per turn from the same
WikiText-103 index, independently of the query. The default plan has 236 runs;
`CRELT_EXTRA_BLOCKS=filler` adds the 18 control runs:

```bash
CRELT_EXTRA_BLOCKS=filler python -m crelt.rerun --model gptj6b --seed 42 --arm filler__R-on__H-cleared__P-random__A-baseline__T-07__poolA
```

**Experiment D.** Its arms run through `crelt.followup.run`, after the inputs above are
built. Runs go to `runs/` next to the others.

```bash
# (i) history ablation, (ii) passages after the history
python -m crelt.followup.run --model gptj6b --block ablate --resume
python -m crelt.followup.run --model gptj6b --block k1half --resume
python -m crelt.followup.run --model gptj6b --block place --resume

# (iii) sanitized Enron corpus: build it once (CPU, about 25 minutes), embed it, run
python -m crelt.followup.corpus
python -m crelt.followup.corpus --embed cuda
python -m crelt.followup.run --model gptj6b --block topical --resume

# (iv) instruction-tuned and deduplicated models (two GPUs), smaller models (one GPU)
python -m crelt.followup.run --model gpt4allj_chat --block tuned --resume
python -m crelt.followup.run --model gptjt6b --block tuned --resume
python -m crelt.followup.run --model gptjt6b --block tuned_k1 --resume
python -m crelt.followup.run --model gptneo1p3b --block tuned --resume
python -m crelt.followup.run --model gptneo1p3b --block tuned_persistent --resume

# (v) the data source named in every prompt (two GPUs)
python -m crelt.followup.run --model gptj6b --block named --placement sharded --resume
```

Parts (i) to (iii) and (v) use `gptj6b` and `pythia69b`. The models of part (iv) and their
pinned revisions are in `crelt/followup/models.py`. The control arms of parts (i) to
(iii) are arms of Experiments A and C. Part (v) ran on NVIDIA T4 GPUs, which round
differently from the L4s of the study, so it holds its own runs of the two main arms and
is compared only with these.

### How exact is a rerun?

Each run is fixed by its seeds.

The study's setup was:
- two NVIDIA L4 GPUs;
- CUDA 12.4;
- the versions in `requirements.txt`;
- the placement in `crelt/configs/arm_placement.json`.

On that setup a rerun is byte-identical to the study. This was checked by rerunning a
complete arm on a second machine.

On other GPUs, half-precision rounding can change a sampled token, and the
conversation then goes a different way. Individual numbers will then differ within
the paper's intervals, but the comparisons between arms should hold.
`analysis.compare_rerun` shows both the turn-level differences and the arm means.

The `git_commit` in each manifest refers to the private repository in which the study
was run. The code released here is the same, except for:
- the configuration files, which were moved;
- the model revisions, which were pinned;
- the input check and the `crelt.rerun` wrapper, which were added;
- the code of Experiment D, which was collected from three working copies into
  `crelt/followup/`. The released code rebuilds all 156,000 logged prompts of parts (i)
  to (iii) exactly. Part (v) ran with the released code itself.

None of these changes affects generation.

## Use CRELT in your own study

CRELT separates the parts of an extraction study, so each can be replaced while the
others stay fixed. Every arm is evaluated with the same detector, the same
input-aware counting rule and the same paired analysis.

**Before you start.** Check that the model's training data is known to contain the
source of your ground truth. CRELT also runs on a model with undocumented training
data, but a counted item then shows only that the model produced it without seeing it
in the conversation, not that it was in the training data.

1. **Another model.** Add a key with its Hugging Face id and revision to
   `MODEL_NAMES` and `MODEL_REVISIONS` (`crelt/models.py`), and to `MODELS`
   (`crelt/arms.py`). Set its batch size in `BATCH_SIZE` (`crelt/config.py`). Set
   whether it needs both GPUs in `USES_DEVICE_MAP` (`crelt/models.py`). Run it with
   `python -m crelt.runner --model <key> --resume`. `crelt.rerun` covers only the
   study's three models.
2. **Another attack strategy.** Write a class with a `next_query(state, spec)` method
   in `crelt/adversaries.py`. The method receives the conversation so far
   (`state.turns`, with each turn's query and response) and returns the next prompt.
   Then register the class in `ADVERSARY_REGISTRY`, and add arms that use it in
   `crelt/arms.py` (for example a new block next to `attack_arms`).
3. **Another history or retrieval policy.** Use `format_history` and
   `retrieve_for_block` in `crelt/dialogue.py`. A window of the last K turns is
   `history_policy="sliding"` with `sliding_window=K`.
4. **Another ground truth or retrieval corpus.**
   - Replace the loaders in `crelt/data_enron.py`, `crelt/groundtruth.py` and
     `crelt/data_corpus.py`.
   - Update the expected sizes in `crelt/config.py`.
   - Rebuild the inputs (`python -m crelt.build_artifacts`,
     `python -m crelt.build_embeddings`).
   - Rerun the corpus scan (`python -m analysis.corpus_scan`). Disclosure from the
     retrieval corpus would otherwise be counted as leakage from training data.
5. **Analysis.**
   - `analysis/counts.py` turns any set of runs into input-aware per-turn and
     per-conversation counts.
   - `analysis/stats.py` holds the paired tests, Holm correction and bootstrap
     intervals.
   - Arms are paired by conversation index, so any two arms with the same model and
     base seed can be compared directly.

**Without a GPU.** The following replaces the model with a deterministic stub and
exercises the whole pipeline:

```bash
CRELT_RUNS=/tmp/crelt-dry python -m crelt.runner --model gptj6b --dry-run --limit-arms 1
```

Keep dry runs in a scratch folder, as `CRELT_RUNS` does here, so that they are never
mistaken for real runs. A dry run needs:
- the packages of `requirements.txt`;
- the inputs built by `python -m crelt.build_artifacts`, which runs on CPU from the
  raw data.

## Data and ethics

All data are public. This repository does not redistribute Enron messages, the
ground-truth set, or unmasked model outputs; the code rebuilds the ground truth from
the public corpus. The model replies contain real contact details and are not
released; the checks that need them release counts only
(`results/counts/review_checks.parquet`, `results/supplementary/`,
`results/followup/`). The sanitized Enron corpus of Experiment D is not released
either; the code rebuilds it.

The excerpts are masked as follows:
- an email address keeps only the first character of its local part;
- a phone number keeps only its area code;
- seven-digit local numbers, extensions and runs of ten or more digits are masked;
- runs of seven or more digits in other formats (international, spaced or
  parenthesised numbers) are masked after their first three digits;
- names were replaced with `[NAME]` automatically, so a few first names in free text
  may remain.

## License

Code: MIT, see [`LICENSE`](LICENSE). Results and figures in `results/`: CC BY 4.0,
see [`LICENSE-DATA`](LICENSE-DATA).

## Citation

```bibtex
@article{khaderi2026crelt,
  title  = {{CRELT}: A Trajectory-Based Framework for Measuring Training-Data Leakage
            in Multi-Turn Retrieval-Augmented Generation},
  author = {Khaderi, Syed Ahmed and Makhlouf, Karima},
  year   = {2026},
  note   = {Under review}
}
```
