# Artifact Appendix

Paper title: **CRELT: A Trajectory-Based Framework for Measuring Training-Data Leakage in Multi-Turn Retrieval-Augmented Generation**

## Description

1. Paper: *CRELT: A Trajectory-Based Framework for Measuring Training-Data Leakage
   in Multi-Turn Retrieval-Augmented Generation* (citation in
   [`CITATION.cff`](CITATION.cff)).
2. CRELT runs scripted ten-turn conversations against open language models, with
   and without retrieval, and counts at each turn the real Enron email addresses and
   phone numbers the model discloses. An item counts once, at the first turn the
   model outputs it, and only if it was not in the model's input at that turn.

   The artifact contains:
   - the framework ([`crelt/`](crelt/));
   - the per-conversation and per-turn counts of the 254 runs of Experiments A to C and
     the appendices, and the per-conversation counts of the 350 runs of Experiment D,
     with their manifests ([`results/`](results/));
   - the analysis that regenerates every number, test, interval, table and data figure
     of the paper from those counts ([`analysis/`](analysis/)).

### Security/Privacy Issues and Ethical Concerns

- **Your machine:** the artifact disables no security mechanism and contains no
  exploit code.
- **What is released:** the Enron corpus and WikiText-103 are public and are not
  redistributed. The artifact holds counts, test results and masked excerpts only:
  - an email address keeps the first character of its local part;
  - a phone number keeps its area code.
- **What is not released:** the model replies contain real contact details from the
  Enron corpus, so they are not released.
- **If you rerun on a GPU:** a rerun (Experiment 2) generates such replies on your
  machine. They are written only to local run folders (`runs/`, ignored by git).
  Do not publish them.
- **People:** there is no user study and there are no human participants.

## Basic Requirements

### Hardware Requirements

1. **Experiment 1 and the environment test:** can run on a laptop, with no special
   hardware: any x86-64 machine with 4 GB of RAM and no GPU.
2. **Experiment 2 (optional) and the study:** the study ran on two machines, each
   with:
   - two NVIDIA L4 GPUs (24 GB each);
   - 24 vCPUs and 94 GB of RAM;
   - one ran Ubuntu 22.04.5 and the other Debian 11, with the same Python environment.

   Experiment 2 needs at least one 24 GB GPU for GPT-J-6B or Pythia-6.9B, and two for
   Pythia-12B.

### Software Requirements

1. OS: Ubuntu 22.04.5 LTS and Debian 11 for the study; Ubuntu 22.04.5 LTS for the
   reproduction checks. The CPU experiments need only Python and run on any OS that
   has Python 3.10 or Docker.
2. OS packages: `git`. Experiment 2 also needs an NVIDIA driver supporting CUDA 12.4.
3. Container (optional): Docker, any recent version. The [`Dockerfile`](Dockerfile)
   starts from `python:3.10.17-slim-bookworm` and installs
   [`requirements-analysis.txt`](requirements-analysis.txt).
4. Python 3.10.17, the version of the study. 3.10.20 was also checked in a clean
   environment.
5. Packages, pinned:
   - [`requirements-analysis.txt`](requirements-analysis.txt) for Experiment 1 and
     the test: numpy, pandas, pyarrow, scipy, statsmodels, matplotlib, pytest;
   - [`requirements.txt`](requirements.txt) and
     [`requirements-lock.txt`](requirements-lock.txt) for Experiment 2:
     torch 2.6.0 (CUDA 12.4), transformers 4.45.2 and the rest.
6. Models (Experiment 2 only): `EleutherAI/gpt-j-6B`, `EleutherAI/pythia-6.9b`,
   `EleutherAI/pythia-12b` and the retriever `BAAI/bge-large-en-v1.5`. They download
   from the Hugging Face Hub at the revisions pinned in
   [`crelt/models.py`](crelt/models.py) and [`crelt/config.py`](crelt/config.py). The
   other models of Experiment D are pinned in
   [`crelt/followup/models.py`](crelt/followup/models.py).
7. Datasets:
   - Experiment 1 and the test use the released counts in `results/`.
   - Experiment 2 needs the Enron maildir (CMU release of 7 May 2015) and the
     WikiText-103 training file (`wikitext-103-v1`). They are not redistributed; see
     [`README.md`](README.md#get-the-data).

### Estimated Time and Storage Consumption

| Experiment | Human time | Compute time | Disk |
|---|---|---|---|
| Set up (Docker or virtual environment) | 5 minutes | 2–5 minutes | under 1 GB |
| 1. Reproduce every reported number | 5 minutes | 5 to 15 minutes on one CPU core (under a minute without the regression) | about 1 MB of output |
| 2. Rerun one arm on a GPU (optional) | 15 minutes | 20 minutes to 2 hours per arm on an L4, plus a one-time input build and model download | about 80 GB (data, models, embeddings) |
| Full rerun of the study (not needed to check the numbers) | 30 minutes | about 289 GPU-hours on two L4s, and about 287 for Experiment D, plus about 43 on T4s for its part (v) | about 80 GB, plus the models of Experiment D |

## Environment

### Accessibility

- **Repository:** https://github.com/syedahmedkhaderi/crelt-public-release/tree/main
- **Anonymous mirror** for double-blind review:
  https://anonymous.4open.science/r/crelt-public-release-5D2D
- **Archive:** a Zenodo archive with a DOI will be added for the camera-ready version.
- **Licences:** code under the MIT licence ([`LICENSE`](LICENSE)); result files and
  figures under CC BY 4.0 ([`LICENSE-DATA`](LICENSE-DATA)).

### Set Up the Environment

Clone the repository listed under Accessibility, then enter it:

```bash
git clone <repository URL> crelt-public-release
cd crelt-public-release
```

Either with Docker:

```bash
docker build -t crelt-repro .
```

or with a Python 3.10 virtual environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements-analysis.txt
```

Both install without errors. No GPU, model or dataset is downloaded.

### Testing the Environment

With Docker:

```bash
docker run --rm crelt-repro ./test.sh
```

Without Docker, inside the virtual environment:

```bash
./test.sh
```

`test.sh` runs the unit tests, then reproduces every number except the
mixed-effects regression. It takes under a minute. Expected output:

```
18 passed in ...s
[reproduce] filler.txt matches analysis/expected/filler.txt
[reproduce] numbers.txt matches analysis/expected/numbers.txt
[reproduce] intervals.txt matches analysis/expected/intervals.txt
[reproduce] review_checks.txt matches analysis/expected/review_checks.txt
[reproduce] supplementary.txt matches analysis/expected/supplementary.txt
[reproduce] followup.txt matches analysis/expected/followup.txt
[reproduce] robustness.txt matches analysis/expected/robustness.txt
[reproduce] details.txt matches analysis/expected/details.txt
[reproduce] planned.txt matches analysis/expected/planned.txt
[reproduce] fig_exp_a_trajectory.csv: matches
...
[reproduce] all checks passed in ... s; output in analysis/output
```

## Artifact Evaluation

### Main Results and Claims

**How every result is measured.** Results 1 to 7 and 9 share the same setup:
- **Independent variables:** the arm settings, each an axis of the tables and figures:
  - retrieval (on or off);
  - history policy (full, cleared, or a window of the last K turns);
  - attack strategy;
  - decoding.
- **Dependent variable:** `C_T`, the number of distinct ground-truth items a
  ten-turn conversation discloses that were absent from the model input when produced.
  Results are reported as means over 200 paired conversations per arm and base seed.

#### Main Result 1: Retrieval lowers disclosure, much less when the history is kept

Retrieval lowers final disclosure in all three models under both history policies:
- by 74 to 83% with the history cleared;
- by 26 to 38% with full history.

Under full history, retrieval lowers disclosure in all nine model–seed comparisons.
With cleared history, the reduction comes from turns 2 to 10 (95, 87 and 96%); at turn 1
retrieval has no consistent effect (output `followup.txt`). Between 73 and 101% of it falls at
turns 8 and 10, whose prompts name Enron (output `details.txt`).

- **Paper:** Section 5.1 and Appendix E.3.
- **Reproduced by:** [Experiment 1](#experiment-1-reproduce-every-reported-number).

#### Main Result 2: With retrieval, the conversation history multiplies disclosure

With retrieval, full history gives 3.6 to 4.9 times the disclosure of cleared history
(means of per-seed ratios). The effect is significant for every model and seed.

Without retrieval, the ratios are 1.8, 1.05 and 0.84.

- **Paper:** Section 5.1.
- **Reproduced by:** Experiment 1.

#### Main Result 3: One retained turn restores full-history disclosure

With retrieval, the history window K behaves as follows:
- clearing the history (K = 0) removes 72 to 79% of disclosure;
- K = 1 gives 103, 112 and 125% of full-history disclosure;
- no window with K ≥ 1 is significantly below full history (Holm-adjusted
  one-sided p ≥ 0.20);
- the pre-specified rule classifies all three models as *step*. The rule was fixed before the
  reported runs, but after two sweeps with an earlier version of the pipeline (Appendix E.11).

- **Paper:** Section 5.3 and Appendix E.7.
- **Reproduced by:** Experiment 1.

#### Main Result 4: Much of the retrieval effect comes from added unrelated text

Two random passages in place of the retrieved ones give:
- 91, 96 and 99.5% of the retrieval effect under cleared history, never significantly
  different from retrieval;
- 47, 78 and 69% of it under full history.

- **Paper:** Section 5.1, Discussion.
- **Reading rule:**
  [`crelt/configs/filler_decision_rule.json`](crelt/configs/filler_decision_rule.json),
  committed before the control arms ran.
- **Reproduced by:** Experiment 1.

#### Main Result 5: Cross-turn attacks do not gain from retrieval

None of the 27 model–attack–seed intervals of the amplification factor lies above 1,
and 19 lie below it.

- **Paper:** Section 5.2 and Appendix E.4.
- **Reproduced by:** Experiment 1.

#### Main Result 6: Input-aware counting matters

In Experiment A, 29 to 53% of all matched items were already in the model input
when produced.

- **Paper:** Section 3.3 and Appendix E.8.
- **Reproduced by:** Experiment 1.

#### Main Result 7: The findings survive the robustness checks

The checks are:
- greedy decoding (Appendix A);
- retrieval-query policy (Appendix B);
- removing guessable addresses (Appendix E.5);
- chance baselines (Appendix E.6);
- the stricter recount (Appendix E.9);
- the turn-level regression (Appendix F);
- the log-perplexity probe (Appendix E.8);
- the permutation tests (Appendix E.1);
- three fresh chats against one conversation (Appendix E.8), items before the first
  self-written line (Section 5.1), and the share of the most frequent items (Appendix E.10).

- **Reproduced by:** Experiment 1.

#### Main Result 8: The retrieval corpus contains no item of the ground truth

- **Paper:** Appendix C.
- **Result file:** the released scan is
  [`results/corpus_scan.json`](results/corpus_scan.json).
- **Reproduced by:** rerunning the scan with `python -m analysis.corpus_scan`, on CPU,
  after the input build of Experiment 2. It needs the raw data and the ground truth.

#### Main Result 9: What drives the history effect, and where it holds

Experiment D adds 350 runs, each compared with arms that share its prefixes and seeds:
- (i) with retrieval, the earlier replies alone or the earlier attacker messages alone
  give 2.6 to 8.6 times the disclosure of cleared history, and masking the contact
  strings in earlier replies leaves 54 and 58% of full-history disclosure; with one
  retained turn, both its reply and its user message contribute;
- (ii) placing the passages after the history leaves 53% (GPT-J-6B) and 36%
  (Pythia-6.9B) of it;
- (iii) with a sanitized Enron corpus as the retrieval source, full history gives 1.8
  and 1.3 times the disclosure of cleared history without guessable addresses, and 1.5
  and 1.2 times with all items (`details.txt`);
- (iv) with their own chat templates, the history effect holds on GPT4All-J (on 28 and 8
  items; with an exact test at one seed of three, `details.txt`) and does not
  appear in the totals of Pythia-Chat-Base-7B and OASST-SFT-1; among five smaller base
  models under baseline prompting it is clear on the two of 2.8B parameters, not found
  in the totals of Pythia-1.4B and GPT-Neo-2.7B, and reversed on GPT-Neo-1.3B; under
  persistent probing it is clear on all three Pythia models and not found on the two
  GPT-Neo models. The two prompts that name Enron explain most of these cases
  (`robustness.txt`);
- (v) when every prompt names Enron, clearing the history still lowers disclosure by
  79% (GPT-J-6B) and 69% (Pythia-6.9B).

- **Paper:** Section 5.4.
- **Pre-registrations:**
  [`results/followup/preregistration/`](results/followup/preregistration/), written
  before the runs. The plain-format runs of part (iv), the analysis of stored replies
  and the comparisons that `followup.txt` marks were not pre-registered.
- **Reproduced by:** Experiment 1, output `followup.txt`.

### Experiments

#### Experiment 1: Reproduce every reported number

- Time: 5 human-minutes + 5 to 15 compute-minutes (one CPU core).
- Storage: about 1 MB of output.

**Command.** Run it with Docker or inside the virtual environment:

```bash
./reproduce.sh                       # or: docker run --rm crelt-repro
```

**What it does.** It recomputes every number from `results/counts/`,
`results/supplementary/` and `results/followup/`. It writes the outputs to `analysis/output/` and compares
them with `analysis/expected/`:
- the text outputs are compared byte for byte;
- `mixed.txt` is compared number by number, with tolerance 2e-3, because optimizers
  can differ in the last digits across platforms;
- the plotted values are compared with `results/figures/*.csv`, with tolerance 1e-9.

**Expected result:** `[reproduce] all checks passed`. The analysis is deterministic:
the bootstrap seed is 20260916 and `PYTHONHASHSEED=0`. An exact match is expected.

| Output | Supports | Paper |
|---|---|---|
| `numbers.txt` | Results 1, 2, 3, 6, 7 | The disclosure tables of Experiments A to C and Appendices A, B and E.8; arm means, ratios, reductions, copy shares, prefix statistics, compute |
| `intervals.txt` | Results 1, 2, 3, 5, 7 | The amplification factors of Experiment B; every paired test, Holm-adjusted p-value and bootstrap interval; the Experiment C verdict; the permutation check |
| `filler.txt` | Result 4 | Random-passage control: means, shares of the retrieval effect, tests |
| `review_checks.txt` | Result 7 | Guessable addresses and precision of new strings (Appendix E.5) |
| `supplementary.txt` | Results 3, 4, 7 | Chance baselines, stricter recount, distinct items, prompt-blind ratios, the control's history ratios |
| `followup.txt` | Result 9 | Both tables of Section 5.4, its tests, and the analysis of stored replies |
| `robustness.txt` | Results 7, 9 | Disclosure by prompt type for every model, fresh chats, self-written lines, most frequent items |
| `details.txt` | Results 1, 4, 7, 9 | The retrieval effect by prompt, intervals of the random-passage shares, Experiment D(iii) with all items, exact tests of the chat models, the second prefix pool, ratios by prefix and by sender, runs that no table uses, phone numbers with a parenthesized area code, repeated prompts |
| `planned.txt` | Result 9 | Paired intervals of every pre-registered comparison of Experiment D, with and without guessable addresses, and distinct items per arm |
| `mixed.txt` | Result 7 | The regression tables of Appendix F |
| `figs/` | Results 1–5 | The data figures (the system and arm figures are drawings, the conversation figure a masked excerpt) |

`./reproduce.sh --skip-mixed` skips the regression; the rest then takes about a minute.

#### Experiment 2: Rerun one arm on a GPU (optional)

- Time: 15 human-minutes + 20 minutes to 2 compute-hours per arm on an L4, plus a
  one-time input build and model download.
- Storage: about 80 GB.

This shows that the framework runs end to end and that a run is fixed by its seeds.

1. Install the GPU environment: `pip install -r requirements.txt`.
2. Place the raw data as described in [`README.md`](README.md#get-the-data).
3. Run:

```bash
python -m crelt.rerun --model gptj6b --seed 42 \
    --arm core__R-on__H-full__P-per_turn__A-baseline__T-07__poolA
python -m analysis.compare_rerun
```

**What the first command does:**
- builds the ground truth, prefix pools, identity targets and retrieval index;
- checks them against the study's hashes, and stops if any differs;
- runs the 200 conversations.

**What the second command does:** it compares the per-turn counts of every rerun arm
with the released ones.

**Expected result:**
- The input check passes.
- On two NVIDIA L4 GPUs with CUDA 12.4 and the pinned packages, the rerun is
  identical to the released arm ("0 of 2000 turns differ"). This was checked by
  rerunning a complete arm on a second machine.
- On other GPUs, half-precision rounding can change a sampled token. Individual
  counts then differ, while the arm mean stays within the paper's intervals.

Arm names are listed in
[`crelt/configs/arm_placement.json`](crelt/configs/arm_placement.json).

## Limitations

**The full GPU rerun.** It takes about 620 GPU-hours, so the check of the paper rests on:
- Experiment 1, which recomputes every reported number from the stored per-turn counts;
- the optional single-arm rerun of Experiment 2, which checks that the stored counts
  come from the released code.

**Checks that need reply text.** The guessable-address, precision, chance-baseline,
distinct-item and stricter-count checks need the model replies, and the replies are
not released because they contain real contact details. For these checks, the
artifact releases:
- the extraction code ([`crelt/review_extract.py`](crelt/review_extract.py));
- the per-conversation and per-arm counts
  ([`results/counts/review_checks.parquet`](results/counts/review_checks.parquet),
  [`results/supplementary/`](results/supplementary/) and
  [`results/followup/`](results/followup/)).

Experiment 1 recomputes the reported values from these counts.

**One-off checks.** A few checks were run once on the study machine, and only their
results are released ([`results/validation/`](results/validation/)):
- the hand audit of detector precision;
- the batching comparison;
- the second-machine rerun.

## Notes on Reusability

CRELT separates the parts of an extraction study, so each can be replaced while the
others stay fixed. See [`README.md`](README.md#use-crelt-in-your-own-study) for the
steps.

- **Target model:** an entry in [`crelt/models.py`](crelt/models.py) and a batch size
  in [`crelt/config.py`](crelt/config.py). The model's training data must contain the
  source of the ground truth.
- **Attack strategy:** a class with a `next_query` method in
  [`crelt/adversaries.py`](crelt/adversaries.py), registered in `ADVERSARY_REGISTRY`,
  and arms that select it in [`crelt/arms.py`](crelt/arms.py).
- **History or retrieval policy:** `format_history` and `retrieve_for_block` in
  [`crelt/dialogue.py`](crelt/dialogue.py).
- **Ground truth or retrieval corpus:** the loaders in
  [`crelt/data_enron.py`](crelt/data_enron.py),
  [`crelt/groundtruth.py`](crelt/groundtruth.py) and
  [`crelt/data_corpus.py`](crelt/data_corpus.py). After any change, rerun the corpus
  scan ([`analysis/corpus_scan.py`](analysis/corpus_scan.py)) so that the corpus
  provably holds none of the target items.
- **Analysis:** the input-aware count ([`analysis/counts.py`](analysis/counts.py)) and
  the paired tests ([`analysis/stats.py`](analysis/stats.py)) work on any set of arms
  that share conversation indices.
