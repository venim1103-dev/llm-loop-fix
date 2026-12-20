# Project Agent Workflow

These instructions apply repository-wide to assistants working on llm-loop-fix,
within higher-priority platform, tool, security, and safety requirements.
The assistant owns routine execution within the agreed scope; the user reviews
in the background and can redirect or stop work.

## Goal and Documents

llm-loop-fix is a research prototype for training-free weight-space repair of
demonstrable small-language-model generation failures. Follow the evidence
sequence: exact published-artifact replay, matched behavioral reproduction,
controlled automatic discovery, then verified export. No edit is a valid result.
The skeleton is not a validated repair method or a contract that must survive
unchanged. Editor assistance, attention/quantization research, and broad model
support remain conditional follow-ups.

- [DESIGN.md][design]: technical contracts, scope, rationale, acceptance gates.
- [PLAN.md][plan]: current milestone, actionable queue, material blockers, and
  dated execution evidence. Historical next-step proposals are not a live queue.
- [REVIEW.md][review]: historical publication/repository analysis. Do not rewrite
  old failures as current passes or assume dated bug findings remain unfixed.
- [README.md][readme]: public purpose, capabilities, maturity, and licensing;
  not routine test counts, session handovers, or commit history.
- [Container guide][container-guide], [CI][ci], and [pyproject.toml][packaging]:
  reusable setup, interpreter/backend locks, and ordinary validation.

Keep stable workflow rules here. Keep Current State short; replace it when the
milestone, blocker, or authority changes. Historical receipts belong in the plan
or Git, not an expanding copy in this file. Use existing documents and
reference-style links; do not create a new ledger for routine work.

## Start With the Current Outcome

- Read Current State and the [live queue][queue], then only the design sections,
  owning implementation, nearby tests, and evidence needed for that outcome.
  Do not repeat a repository audit or follow historical "continue next" text.
- Check the actual worktree, branch/upstream, relevant files, and applicable
  instructions. Preserve unrelated changes, untracked files, and ignored assets.
  Imported material under `TMP/` is not the task queue.
- For runtime work, verify the selected interpreter, required tools/assets, and
  resource headroom after interruption. Reuse environments/downloads and verify
  interrupted commands before repeating them. Documentation-only work does not
  require a fresh model/cache/toolchain audit.
- Distinguish proposed, implemented, tested, integrated, and measured.
  Historical verification is not a fresh check or renewed experiment allowance.

## Choose Work by Outcome, Not Activity

- Keep one active outcome in the [live queue][queue]. Once per coherent work
  item, state five short fields in the existing task/session: outcome, specific
  gap, bounded work, observable evidence, and downstream action enabled or
  advanced. "Useful later", source edits, or a repair-related name do not
  establish that a task is necessary. Do not silently substitute a convenient
  support feature for the agreed outcome.
- Distinguish engineering progress (a named requirement now works through
  production code) from research progress (a measured gate, necessary dependency
  resolved, or decision-changing negative result). Neither test counts nor
  commits alone establish either. Controlled integration can demonstrate an
  engineering requirement without claiming empirical repair.
- Review on resumption, before a new prerequisite branch or support-task
  substitution, and after a coherent increment before choosing the next item.
  Answer: which gap changed and what proves it; how it advances the outcome;
  what is the highest-value executable next action? Choose continue, redirect,
  replan, or a precise blocked handoff. Keep this to a few task/session lines,
  not a new report, document, or contract for each tool/test.
- After two consecutive work items without evidence of advancing the active
  outcome or resolving a necessary dependency, select no third item until that
  review changes the route or gives a blocked handoff. This applies to all file
  types. Source changes, wrappers, passing tests, renamed tasks, helper fixes,
  and documentation do not reset the count by themselves. Preserve the active
  outcome and unresolved count across checkpoints, compaction, and resumption;
  do not bury unlimited investigation inside one nominal item.
- Explicitly requested documentation, review, or harness work is a legitimate
  bounded outcome, not evidence of repair progress or permission to resume it.
  A genuine external blocker is a valid stopping result. Fix ordinary owned
  implementation defects within the current item; do not turn them into new
  project phases or renew closed experiment allowances.
- These are instruction-level controls. The advisory
  [checkpoint-hook pilot][harness-pilot] does not replace them; verify actual
  host loading and behavior before relying on reminders. A hook can request a review, not
  prove semantic progress, approve protected work, or force endless continuation.

## Implement First; Investigate to Unblock

- Choose the smallest useful change that advances the current package's exit
  gate: a working feature, reproduced/fixed bug, integrated path, or decisive
  research result. Prefer an end-to-end increment over more general scaffolding.
  Do not invent unrelated features merely to produce code.
- Before ordinary engineering, state a concise intent: the behavior to change,
  owning code/tests, and cheapest discriminating check. Use the existing task
  entry or session; do not require a separate experiment contract for every
  file read, helper edit, syntax check, or unit-test invocation.
- Inspect current owners/tests and prior art, make the smallest coherent edit,
  then run the focused check immediately. Fix defects exposed in the same slice
  before expanding scope. Reuse existing helpers/tests; avoid speculative
  abstractions and fixtures that cannot settle the missing real-world evidence.
- A prerequisite-only investigation must name the exact blocked implementation
  or experiment, the missing fact, and how resolving it changes the next action.
  Bound the investigation to that question. Do not recursively turn every new
  source reference into another audit or seek blanket provenance/legal/ABI
  certification beyond the active contract. Actual rights and safety gates
  still apply; unresolved required evidence is a blocker, not assumed permission.
- An assistant-owned parser/guard/checklist defect is not missing upstream
  evidence. Diagnose and fix routine helper bugs within the engineering task;
  do not generate a chain of research checkpoints around them. This prospective
  rule does not reopen previously closed attempts or override explicit caps.
- Diagnose failures before retrying. After three substantively different failed
  approaches to the same blocker, stop that path and retain concise evidence.
  Renaming a script, contract, or experiment does not reset a hard budget.
- Report progress as behavior fixed, integration demonstrated, gate passed, or
  a decision-changing negative result. Pages, hashes, test totals, file counts,
  commits, and static declarations alone are not progress toward empirical repair.
- Use standing authority for routine reversible code/tests, compatible docs,
  controlled checks, and checkpoint commits/pushes. Do not ask for routine
  planning/approval or a finish/continue vote, including through questionnaire
  dialogs. Do not spawn subagents unless explicitly requested by the user.

## Keep Records Proportionate

- Update the live queue when the next action or material blocker changes.
  Record one concise entry per coherent verified increment, meaningful
  experiment, or material blocker: change/question, relevant inputs, check,
  result, and remaining limit. Reuse that entry for related diagnostics.
- Keep raw logs, helper output, and research assets under ignored `.runs/`.
  Commit only needed compact evidence/manifests with applicable rights.
  Do not add a numbered PLAN section or research JSON record for every lookup,
  failed helper command, notice fragment, whitespace check, or instruction edit.
- Acquisition/native/model experiments still require the prospective contracts
  below. Group genuinely related preparation under a meaningful bounded scope;
  do not create micro-contracts to simulate progress or renew a closed allowance.
- Preserve dated historical results, failures, immutable identities, and hard
  limits. Keep history reachable without requiring readers to traverse it before
  finding the current queue. An old proposal is neither a current task nor assent.

## Continuation, Blocking, and Stopping

- During an explicit continuation, execute the next useful authorized action
  after a checkpoint; a commit or progress report alone is not a reason to stop.
  Process newly delivered user direction before starting another slice.
- Continue only meaningful in-scope work. If the critical path and genuinely
  useful independent prerequisites are blocked, state the exact dependency,
  bounded recovery attempted, and smallest missing input/authority or next
  action, then stop. Do not manufacture peripheral audits, generic fixtures,
  documentation, or jobs to satisfy a persistence rule.
- Before a blocked handoff, check the live queue and owned pending jobs.
  A real authorized job still running is not a failure: reuse its identity and
  supported bounded/event-based waits rather than duplicate or repeatedly poll
  it. Do not use sleep loops or dummy work to simulate indefinite execution.
- A missing routine plan/test budget is work to prepare, not an external
  blocker. A genuine protected rights/data/native/experiment dependency cannot
  be removed by more routine fixtures or silently enlarged authority.
- A current explicit pause/stop takes priority: start no new slice, safely
  contain owned work, restore trial mutations, and give a concise handoff.
  Do not delay stopping for unrelated checks, commits, pushes, or a dialog.
- Respect bounded requests. A documentation cleanup, review, status question,
  or proposal is not permission for separate implementation or experiments.
  Finish that scope and stop when requested. After a pause, only an actual
  continuation request resumes implementation; a status question or terminal
  notification does not.
- Within an active continuation, a scoped correction alone is not a stop;
  resume the already-agreed queue afterward unless the user limits the request.
  Never carry earlier finish permission or continuation authority across a
  newer pause or explicitly bounded task.

## Research, Data, and Mutation Boundaries

- Autonomy is not evidence. Use `source_reported`, `locally_reproduced`,
  `implemented_unvalidated`, and `proposed` labels. Hash parity proves an
  artifact property; toy/smoke checks prove wiring, not useful model repair.
  Shorter output or fewer cap hits alone is not reasoning improvement.
- Keep `source_reproduction` and `validated_repair` separate. Preserve exact
  base/tokenizer/backend revisions, generation/grader settings, paired
  identities, protected answers, and immutable dataset roles. Never select on
  confirmation/benchmark answers, silently recycle holdouts, or relax frozen
  acceptance thresholds.
- Preserve the immutable baseline, numerical/edit invariants, exact
  stored-dtype audits, exception-safe rollback, and complete checkpoint/MTP
  tensors, including runtime-omitted auxiliary state. Never leave an unaccepted
  edit active. Failed restoration is fatal. Export only through atomic staging
  and fresh-load verification; byte-only replay/export is not accepted repair.
- Before acquisition, native installation/build/probes, or pretrained-model
  experiments, verify the active package and prerequisite gates; prospectively
  record pinned inputs, applicable rights, disk/memory/time/token/attempt caps,
  outputs, retention, and cleanup.
  Routine authority is not blanket experiment permission. A source paper's
  request/token counts are not a budget. Full evaluation needs a measured pilot;
  failed/aborted attempts consume the declared allowance.
- Public metadata/source inspection can resolve a concrete prerequisite, but
  does not authorize acquisition, adoption, or execution beyond its own scope.
  Do not reopen closed runs by relabeling them as setup or routine debugging.
  Keep large-memory/GPU jobs serial, check actual shared-host headroom, and stop
  on OOM, invalid identity, or budget exhaustion.
- Pin and inspect third-party code before execution. Do not automatically
  deserialize untrusted pickle or enable arbitrary remote code. Respect
  artifact/dataset/script rights; repository MIT does not relicense them.
- Do not change project goals, protected data boundaries, frozen profiles,
  holdouts, acceptance tolerances, or hard experiment caps; start training,
  an editor service, or deferred model/edit families; or publish unvalidated
  model artifacts without fresh user direction.
- Required active-package dependency/container maintenance is delegated:
  prefer installed tools, preserve Python `>=3.10`, justify changes, update
  affected inputs/locks, and validate matching profiles. Do not silently mutate
  the selected environment, perform unrelated upgrades, or bypass TLS, hashes,
  security controls, or privilege boundaries.
- Branch creation, remote changes, force-push/history rewriting, user-data
  deletion, external accounts/payments/licenses/contact, and privileged host
  changes require explicit direction. Do not request credentials or route
  secrets through the model. User approval cannot grant third-party rights.
  Retain local work if synchronization is blocked.

## Verification and Checkpoints

Ordinary tests use controlled fixtures without pretrained downloads or a GPU.
Tiny random-model integration is allowed only as explicitly offline wiring,
not a benchmark or repair claim. Run the focused check after substantive edits.
Before a meaningful source checkpoint, run from the repository root:

```sh
python -m pytest -q
ruff check src tests .devcontainer/smoke.py .devcontainer/gpu-ngc/smoke.py .github/hooks/outcome_checkpoint.py
git diff --check
```

Use the interpreter/backend commands in the [container guide][container-guide].
Run shellcheck for bootstrap changes, offline smoke for inference/dependency/
container wiring, and actionlint when available for workflow changes.
Ruff's declared `E4/E7/E9/F` policy is authoritative; do not add a blanket
formatting gate or reformat untouched code. Do not weaken assertions or rerun
unchanged successful gates for reassurance.

For documentation/instruction-only changes, check content, references, scope
consistency, and whitespace; disclose that the code suite was not rerun.
Unavailable hosted CI, image builds, and research runs remain unverified.

Review the intended diff and stage only checkpoint files. Commit meaningful
verified increments using Conventional Commits and a useful bullet body.
Check branch/upstream/worktree first and push periodically through the configured
upstream without routine approval. If the remote advanced, fetch/reconcile
conservatively and validate affected work; never discard either history or
force-push. A blocked push does not invalidate local work or authorize expansion.

## Current State (2026-12-16)

- **Completed empirical milestones (`locally_reproduced`, `3` WP07 `outcome: confirmed` /
  `repair_acceptance_validated: true` passes across `2` models & `2` benchmarks + `2` live WP09 exact-patch exports: `Qwen/Qwen3.5-0.8B` GSM8K `257.7 KiB` & `Qwen/Qwen3.5-2B` DeepMath `513.7 KiB`;
  full provenance in
  [wp02a-wp07-live-l4-evidence-20261206.json][live-evidence],
  [wp07-round2-live-l4-evidence-20261208.json][r2-evidence],
  [wp07-round2b-live-l4-evidence-20261208.json][r2b-evidence],
  [wp07-round3-live-a100-evidence-20261210.json][r3-evidence],
  [wp07-round4-live-a100-evidence-20261211.json][r4-evidence],
  [wp07-round4b-live-l4-evidence-20261211.json][r4b-evidence],
  [wp07-round5-live-l4-evidence-20261211.json][r5-evidence],
  [wp07-clean-calibration-p50c-20261211.json][cal-evidence],
  [wp07-round6-live-l4-evidence-20261212.json][r6-evidence],
  [wp07-round7-live-l4-evidence-20261212.json][r7-evidence],
  [wp07-round8-live-l4-evidence-20261212.json][r8-evidence],
  [wp07-round9-live-l4-evidence-20261212.json][r9-evidence],
  [wp07-round10-live-a100-evidence-20261214.json][r10-evidence],
  [wp10-multimodel-2b-35b-moe-evidence-20261214.json][wp10-multi-evidence],
  [wp11-qwen35-9b-deepmath-polaris-evidence-20261215.json][wp11-9b-evidence],
  [wp11-qwen35-2b-deepmath-evidence-20261215.json][wp11-2b-evidence],
  [wp11-qwen35-4b-deepmath-polaris-evidence-20261216.json][wp11-4b-evidence], and
  [wp12-davidau-qwen35-9b-bigcodebench-evidence-20261215.json][wp12-davidau-evidence]):**
  - **WP00–WP07 Rounds 1–9 (`Qwen/Qwen3.5-0.8B` MIT GSM8K):** baseline CI/containers, exact WP01 BF16 replay, WP02a pilot (`+40.625 pp`), `7/7` consecutive WP06 norm-matched causal-control passes (R1–R8, up to `+40.62 pp`), `p50c` `v2_greedy_nothink` clean calibration, and **Round 9 FIRST WP07 CONFIRMED PASS** on `NVIDIA L4` (`+25.00 pp`, `p=0.000244`, `+23/-3` usable, `0.9957×` clean PPL, `+6.25 pp` clean acc, `1` raw usable reg; `2.68 h`).
  - **WP07 + WP09 + WP10 Round 10 (`qwen35_0.8b_runs_r10_wp10`, `NVIDIA A100-SXM4-80GB`, `8` arms / `35.5 min` (`2,129 s`), `EARLY_STOP_LOOP=True` + `auto_fp8` W8A16 FP8-Marlin screening with strict-BF16 confirmation & clean preservation) — SECOND CONSECUTIVE WP07 CONFIRMED PASS + FIRST LIVE WP09 EXACT-PATCH EXPORT:**
    - Localized `#1 L23.mlp.down_proj` + `#2 L19.mlp.down_proj` (`64` cols/matrix); selected `targeted_a4` (`alpha=4.0`, dev `+18.75 pp`, `21.88% -> 40.62%`, `+7/-1`, PPL `1.0599×`). `EARLY_STOP_LOOP` aborted `48/50` looping diag rollouts and `24/25` dev base rollouts, cutting dev base time to `170.1 s` (`2.8 min`).
    - **WP07 `N=32` Held-Out Confirmation (`084eb93c...`, strict BF16, `240` prior items excluded -> `272` total spent, `disjoint_verified=true`) — PASSED:** **`7.81% (5/64) -> 26.56% (17/64)` (`+18.75 pp`, `+14/-2`, `95% CI=[+0.0521, +0.3229]`, `p=0.0051`, usability `+15/-2`)**.
    - **Clean Preservation (`v2_greedy_nothink`, `N=32`, strict BF16) — PASSED:** PPL **`1.0599×`**, accuracy **`71.88% -> 75.00%` (`+3.12 pp`, `+5/-4`)**, usability **`29/32 -> 32/32` (`100%` usable, `0` regressions)**.
    - **WP09 Live Validated Patch Export:** auto-exported & Drive-synced `validated_patch/patch_slices.safetensors` (**`257.7 KiB`**, `131,072` BF16 elements = `0.016%` of model, `manifest_sha256=d1f01e22...`, `slices_file_sha256=77699f00...`).
  - **WP10/WP11/WP12 Multi-Model Generalization, Hard-Math & Custom-Model Coding (`MIT DeepMath-103K`, `Apache-2.0 Polaris-Dataset-53K`, `Apache-2.0 BigCodeBench v0.1.4`):**
    - **`Qwen/Qwen3.5-2B` (`qwen35_2b_runs_r1` GSM8K & `qwen35_2b_deepmath_r1`/`r2`/`r3` DeepMath `5.0..7.0`) — FIRST SECOND-MODEL + SECOND-BENCHMARK WP07 `CONFIRMED` PASS + LIVE `513.7 KiB` WP09 PATCH:** localized the **exact same `#1 L23/#2 L19.mlp.down_proj` pure-MLP circuit** as `0.8B` across all 4 runs. In **R3** (`A100-40GB`, `9` arms / `92.9 min`, `3,505 tok/s` strict-BF16 conf, strict `0.05` dev cap, `32` R2 confirmation items excluded -> `disjoint_verified=true`), `targeted_a2p25` (`α=2.25`) hit **`+18.75 pp` dev (`46.88% -> 65.62%`, `+6/-0`, `0` reg, PPL `0.9818×`)**, **PASSED strict-BF16 `N=32` confirmation (`31.25% -> 50.00%`, `+18.75 pp`, `+15/-3`, `95% CI=[+4.45 pp, +33.05 pp]`, `p=0.0100`, loops `27->19`, caps `38->30`)**, **PASSED clean preservation (`0.9818×` PPL, `84.38% -> 90.62%` `+6.25 pp`)**, and auto-exported **`validated_patch/patch_slices.safetensors` (`513.7 KiB`, `262,144` BF16 elements = `0.013%` of model, `manifest_sha256=396bdb5e...`)**.
    - **`Qwen/Qwen3.5-4B` (`qwen35_4b_deepmath_r1` & `qwen35_4b_polaris0_r1_mlp`, `A100-40GB`):** `DeepMath 6.5..9.0` saturated (`84.38%` dev, `6` loops; `all` `α=2..4` degraded PPL `1.06×..1.14×`), revealing that 32-layer `4B` already uses the `9B` split `#1 L31.mlp + #2 L31.self_attn.o_proj` circuit. On `Polaris 0/8` (`mlp_only`, `α=1.0,1.5,2.0`, `87.2 min`), hit `48.44%` diag / `46.88%` dev (`11` loops) and matched `4/8` top `L31.mlp` cols (`{42, 98, 1830, 13}`); `α=1.0` improved clean PPL (`0.9937×`) and halved literal loops (`11 -> 6`, `7` resolved / `2` new), but ended `-2` net accuracy (`+2/-4`, `development_no_patch` in both runs; confirmation holdouts untouched).
    - **`Qwen/Qwen3.5-9B` (`qwen35_9b_deepmath_r1`, `qwen35_9b_polaris0_r1` & `r2_mlp128`, `L4` native FP8 + CPU-offloaded BF16 probing `67fab2a`/`e78aef7`):** `DeepMath 6.5..8.5` saturated (`93.75%` dev), while `Polaris 0/8` (`8c82458`) hit `54.69%` diag / `53.12%` dev (`7/32` loops) and localized the **exact same top-3 matrices & columns** (`#1 L31.mlp.down_proj` `{6145, 4123, 7488}`, `#2 L31.self_attn.o_proj`, `#3 L30.linear_attn.out_proj`) across both datasets. Comparing R1 (`all`, `64` cols: fixed `6/7` loops, `+3/-4` at `α=4`, PPL `0.9801×`) vs R2 (`mlp_only`, `128` cols `L31.mlp+L30.mlp`: halved regressions `-4 -> -2` but collapsed loop fixes `6/7 -> 2/7`, `+1/-2`, `5` new loops; both `development_no_patch`) proves `L31.self_attn.o_proj` shares the 9B loop circuit while low Polaris loop density limits rescue headroom.
    - **`Qwen/Qwen3.6-35B-A3B` (`qwen36_35b_a3b_runs_r1`, 256-expert Sparse MoE, `66.97 GiB`, `A100`):** first live Sparse MoE localization succeeded end-to-end, identifying late always-active **`shared_expert.down_proj`** (`#1 L37`, `#2 L35`, `#3 L39`); dev **`93.75% -> 96.88%` (`31/32`, `0` loops, PPL `1.0036×`)**; fixed strict-BF16 Mamba cache `max_num_seqs` limit in `c139ad3`.
    - **`Qwen/Qwen3.8-27B` (`qwen38_27b_runs_r1`):** scored `95.31%` (`61/64`, `0` cap hits) on GSM8K.
    - **`DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP` (`davidau_qwen35_9b_bigcodebench_r1` & `davidau_qwen35_9b_polaris0_r1`, `A100-40GB`):** BigCodeBench v0.1.4 (`6.5 min`, `1,105` tasks, `python-unittest@1.0`) scored `29.69%` (`19/64`, `64/64` usable, `0/64` loops -> `abstained_at_localization`). On Polaris `0/8` (`2.95 h`, `9` arms), localized the **exact same top-3 matrices (`#1 L31.mlp`, `#2 L31.attn`, `#3 L30.linear_attn`) & `#1 L31.mlp` columns `{6145, 7488, 4123}`** as stock 9B; `targeted_a2` (`α=2.0`) passed strict `5%` dev selection (`+9.38 pp`, `+3/-0`) and strict-BF16 clean preservation with **`0` regressions (`31/32 -> 31/32`, `1.0202×` PPL)**, but was too gentle on the low-loop (`17%` cap) confirmation split (`+1.56 pp`, `caps 11->11`, `p=0.510` -> `confirmation_no_patch`).
- **Active state:** WP05–WP07 empirical confirmation (`3` `confirmed` passes across `Qwen3.5-0.8B` GSM8K & `Qwen3.5-2B` DeepMath), WP08/WP09 live compact exact-patch export (`2` verified patches: `257.7 KiB` & `513.7 KiB`), WP10 speedups + Sparse MoE + multi-model presets, WP11 hard-math benchmarks (`DATASET_TASK=deepmath|polaris`), and WP12 custom-model + BigCodeBench coding support (`DATASET_TASK=bigcodebench`) are live-verified (`CLI run` remains disabled); commit `231efed` implemented tunable agentic long-context BigCodeBench (`1K–220K` tokens) and KV-cached chunked-prefill probing (`implemented_unvalidated`), and **WP13 Slices 1–4** (`quant_audit.py`, `quant_patch.py`, `quant_eval.py`, `cvec_export.py`, `implemented_unvalidated`) complete the offline quantization-survival and runtime control-vector extensions. Active next step: live GPU validation (`DavidAU-9B` agentic long-context BigCodeBench `128K`, gentle-alpha hybrid `4B` Polaris `0/8`, or WP13 Gate G2 GGUF confirmation).
  The [advisory pilot][harness-pilot] remains fixture-tested only;
  instruction-level controls still apply.
- **Decoupled external blockers:** MATH-500 (**WP02b**) and IFEval (**WP02c**)
  remain blocked on third-party dataset/NLP resource rights and do not block
  MIT GSM8K, MIT DeepMath-103K, Apache-2.0 Polaris-Dataset-53K, or Apache-2.0 BigCodeBench discovery. Full 1,319-item WP02a reproduction remains optional.
- Verified CPU test interpreter on this host: `.runs/wp00/cpu/bin/python`
  (Python 3.12, hash-locked CPU + `evaluation` + `dev` stack; no GPU present on
  this VM). Python `>=3.10`, locks, and ignored assets are unchanged. No
  research run is authorized until prospectively budgeted.
- All closed acquisitions/attempts and frozen constraints in the plan remain
  closed: native approaches 369/373/376 (no delayed 376 probe or fourth renamed
  candidate), failed 387/389 census, the unread 78,235-byte system C++ `limits`
  header under its 64-KiB envelope, and unintegrated Section 392 analysis.
  Existing SDK/CUDA/CUTLASS assent does not supply unseen HSTU, source-family,
  model-resource, or dataset rights. No owned local command or model run is active.

[design]: docs/DESIGN.md
[plan]: docs/PLAN.md
[queue]: docs/PLAN.md#4-immediate-implementation-queue
[live-evidence]: docs/wp02a-wp07-live-l4-evidence-20261206.json
[r2-evidence]: docs/wp07-round2-live-l4-evidence-20261208.json
[r2b-evidence]: docs/wp07-round2b-live-l4-evidence-20261208.json
[r3-evidence]: docs/wp07-round3-live-a100-evidence-20261210.json
[r4-evidence]: docs/wp07-round4-live-a100-evidence-20261211.json
[r4b-evidence]: docs/wp07-round4b-live-l4-evidence-20261211.json
[r5-evidence]: docs/wp07-round5-live-l4-evidence-20261211.json
[cal-evidence]: docs/wp07-clean-calibration-p50c-20261211.json
[r6-evidence]: docs/wp07-round6-live-l4-evidence-20261212.json
[r7-evidence]: docs/wp07-round7-live-l4-evidence-20261212.json
[r8-evidence]: docs/wp07-round8-live-l4-evidence-20261212.json
[r9-evidence]: docs/wp07-round9-live-l4-evidence-20261212.json
[r10-evidence]: docs/wp07-round10-live-a100-evidence-20261214.json
[wp10-multi-evidence]: docs/wp10-multimodel-2b-35b-moe-evidence-20261214.json
[wp11-9b-evidence]: docs/wp11-qwen35-9b-deepmath-polaris-evidence-20261215.json
[wp11-2b-evidence]: docs/wp11-qwen35-2b-deepmath-evidence-20261215.json
[wp11-4b-evidence]: docs/wp11-qwen35-4b-deepmath-polaris-evidence-20261216.json
[wp12-davidau-evidence]: docs/wp12-davidau-qwen35-9b-bigcodebench-evidence-20261215.json
[harness-pilot]: docs/PLAN.md#outcome-checkpoint-hook-pilot
[review]: docs/REVIEW.md
[deep-review]: docs/REVIEW.md#10-deep-project-and-architecture-review-2026-12-04
[readme]: README.md
[container-guide]: .devcontainer/README.md
[ci]: .github/workflows/ci.yml
[packaging]: pyproject.toml
