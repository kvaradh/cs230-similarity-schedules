# Working conventions

Solo project. These are the conventions it was built under.

## Branches

- `main` stays runnable. Never commit code that does not import.
- Work on `phase/<n>-<name>` or `feat/<short-name>`, merge when the phase is green.
- Milestone and report snapshots get a tag: `milestone-2026-11-10`, `final-2026-12-04`.

## Commits

Present tense, scoped, one logical change each.

    data: curate ChEMBL CDK2, scaffold-disjoint split
    surrogate: 5-member D-MPNN ensemble + ECFP4 baselines
    eval: bindingness probe over 10 leads
    docs: record final similarity floor decision

Avoid `wip`, `fixes`, `update`. A reader should be able to reconstruct the project from
`git log` alone.

## Results are artifacts, not commits

Numbers live in `results/<run_id>/` with the config that produced them. Do not commit
large outputs or checkpoints. Commit the config and the summary table.

When a run produces a number that goes into a writeup, note the `run_id` beside it in
the draft so it can be traced later. In the final report this is automatic:
`scripts/emit_numbers.py` writes the source run beside every number.

## Decisions go in docs/

When an item in `docs/03-open-questions.md` is settled, fill in its Decision, Date, and
Reasoning fields and commit that change on its own. The report needs the reasoning, not
just the value.
