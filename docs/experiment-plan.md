# Pilot experiment plan

This is the plan for the GapQuest field pilot, written before the pilot starts.
The experiments, the metrics and the analysis code are fixed here and in git. Any
change after launch is listed in "Changes after launch" at the end, with the
reason, and reported in the paper.

At launch: tag the commit `pilot-2027-start` and register this plan on
[OSF](https://osf.io/registries), so its date can be checked.

## Questions

| Claim ([novelty.md](novelty.md)) | Question | Experiment | Status |
| --- | --- | --- | --- |
| N1 | Does ranking by value of information teach science more per person than the transparent weighted score? | `ranker-2027` | Confirmatory: the one primary test |
| N4 | Does coordination spread people over more gaps? | `coordination-2027` | Exploratory: a small pilot rarely puts two people on one gap |

Both run at the same time and are independent: every list is interleaved, and
each install is also in one coordination arm.

## Participants

* Adults in New Jersey recruited through nature groups, naturalist clubs and
  universities, using the web app or a test build of the phone app.
* Only installs whose owner chose "Take part" are recorded
  ([privacy.md](privacy.md)). An install is the unit: one random id per device.
* Left out of the analysis: ids not made by the app (not starting `gq-`), and the
  maintainer's and testers' ids, listed at launch in
  [`pilot-2027-exclude.txt`](pilot-2027-exclude.txt) (one per line; still empty).
* Only events from the launch day (00:00 UTC) to six weeks later count. Anything
  logged while testing before launch, or after the end, is left out.

## Design

**`ranker-2027`: team-draft interleaving.** Every list mixes the VOI ranker and the
weighted ranker ([interleaving.py](../ml/src/gapquest_ml/interleaving.py)). Each
round, the ranker with fewer picks (a coin flip when level, seeded by the list id)
adds its best quest not yet in the list, so both rankers get the same share of
top places. Each quest remembers which ranker picked it (its team). Each person
compares both rankers in every list, which needs far fewer people than an A/B
split.

**`coordination-2027`: split by install.** Each install gets "off" or "on" from a
hash of its id, about half each, and keeps it. With "on", quests that other people
started (asked for directions) in the last 7 days, and have not reported yet, are
worth less to the VOI ranker, and the card says how many others are on them.

## Metrics

### Primary (ranker-2027)

**Bits learned per install, VOI minus weighted.**

1. Each on-site search report (`found` or `not_found`) is credited to the team of
   that install's latest interleaved impression of the same quest, if it was at
   most 7 days earlier. Reports without such an impression are not credited.
2. What the report taught is measured in bits, with the belief logged at the
   impression (`p_present`, `p_detect`): a find teaches H(p); a miss teaches
   H(p) − H(p′), where p′ is the belief after a miss. H is binary entropy.
3. For each install with at least one credited report: bits credited to VOI minus
   bits credited to weighted.
4. Result: the mean of that difference over installs, with a 95% bootstrap
   interval (10,000 resamples of installs, seed 2027), and a two-sided exact sign
   test on how many installs had VOI ahead versus weighted ahead.

VOI "wins" if the sign test gives p < 0.05 and the mean difference is above zero.
This is the only test the pilot is judged on.

### Secondary (reported, not tested for significance)

* Interleaving preference: in each list with at least one `start`, which team's
  quests got more starts.
* Per team: start rate per impression, credited reports, find rate, bits per
  report.
* For `coordination-2027`, by arm: distinct cells and distinct species per 100
  starts, and the share of starts on a quest another install had started in the
  7 days before.

## Size and length

* Run for **6 weeks** from the launch date, then stop. The length is fixed in
  advance; the results are not looked at to decide when to stop.
* Aim: 80–100 installs taking part, so that enough of them go out and search.
* Power: the primary test is paired over installs. To detect a medium effect
  (standardised difference 0.5) with 80% power at α = 0.05, the sign test needs
  about 52 installs with credited reports (a paired t-test would need about 34,
  but assumes more about the data). Offline, VOI taught about three times more than the
  weighted ranker (0.73 against 0.24 bits per person's top 10 in New Jersey,
  2026), so the effect may be larger. The risk is too few search reports, not too
  small an effect.
* If fewer than 20 installs have credited reports, the result is reported as a
  descriptive pilot result only, without a test.

## Analysis

The analysis is code, written before launch:
[`pilot.py`](../jobs/src/gapquest_jobs/pilot.py), with tests.

```bash
uv run gapquest-jobs pilot-report --start <launch day, YYYY-MM-DD> \
  --exclude-file docs/pilot-2027-exclude.txt --out docs/results/pilot-2027.json
```

It reads `quest_events` from Supabase (`DATABASE_URL`). `--start` keeps only the
six weeks from the launch day (`--weeks 6` is the default); the report records the
window and how many ids were left out.

Both steps also run in GitHub, so nobody needs the database password on their own
computer: **Actions > Pilot > Run workflow**
([`pilot.yml`](../.github/workflows/pilot.yml)), with `check` (owner step 7 below)
or `report` and the launch day (owner step 8; the JSON is saved as the `pilot-2027` build
artifact). The workflow only reads the database.

A test runs the whole chain on a local copy before launch: the API with exactly
`GAPQUEST_EXPERIMENTS = "ranker-2027,coordination-2027"`, two installs (one per
coordination arm), a find on site, then the launch check and the analysis on what
the API logged
([`test_experiments.py`](../services/api/tests/test_experiments.py),
`test_launch_setting_logs_what_the_pilot_analysis_needs`).

## Known limits

* **Sparse outcomes.** Most people open quests; few go and search. The primary
  metric uses only search reports, so it depends on enough people going out.
* **Only on-site reports count.** A report counts only within 1 km of the quest,
  so a few honest reports may be lost to GPS error.
* **Distance affects choices.** Both rankers favour near quests, but differently.
  The logged distance lets the paper check how much distance explains.
* **Coordination needs overlap.** With few people spread over a state, few quests
  are held by two people at once; that is why N4 is exploratory.
* **The learned ranker is not tested.** The pilot compares VOI and weighted only.
  Its events are the training data for the learned ranker afterwards.

## Launch checklist

Status on 2026-12-17. The ticked items were checked in the code named. The
numbered items are decisions, accounts or production changes that only the owner
makes; do them in this order. None of them has been done yet.

### What the code already does

* [x] Both experiments are fixed in code and run only when named in
  `GAPQUEST_EXPERIMENTS`
  ([`experiments.py`](../services/api/src/gapquest_api/experiments.py)).
* [x] Every impression logs the install's arms, its team, and the belief
  (`p_present`, `p_detect`) the primary metric needs; search outcomes are logged only
  when made on site (within 1 km) and only for installs taking part
  ([`main.py`](../services/api/src/gapquest_api/main.py)).
* [x] Only installs whose owner chose "Take part" are recorded, and each device shows
  its install id on the privacy page
  ([`privacy.tsx`](../apps/mobile/src/app/privacy.tsx),
  [`consent.ts`](../apps/mobile/src/lib/consent.ts)).
* [x] The analysis is code with tests: primary metric, bootstrap interval, sign test,
  secondary metrics, coordination by arm
  ([`pilot.py`](../jobs/src/gapquest_jobs/pilot.py),
  [`test_pilot.py`](../jobs/tests/test_pilot.py)).
* [x] The analysis counts only the fixed six weeks from the launch day (`--start`), and
  reads the ids to leave out from a file in git (`--exclude-file`).
* [x] A launch check (`gapquest-jobs pilot-check`) says whether new impressions carry
  both arms, a team and the belief, and names what is missing. It fails the run when
  something is missing.
* [x] A read-only, hand-run workflow runs the check and the analysis in GitHub
  ([`pilot.yml`](../.github/workflows/pilot.yml)).
* [x] A test runs the launch setting end to end on a local copy (see "Analysis").
* [x] The nightly `db-size` job warns before the database fills up
  ([`data-refresh.yml`](../.github/workflows/data-refresh.yml), see "Database size").
* [x] The privacy address's domain receives mail: `getgapquest.com` has MX records
  (Cloudflare Email Routing, checked with `dig MX getgapquest.com`). Whether
  `privacy@` itself is forwarded is owner step 2.

### What only the owner can do

1. **Ethics.** Decide whether the pilot needs an ethics (IRB) review for the
   paper's venue. If yes, ask the review board of the partner university (or an
   independent board) before recruiting anyone, with this plan,
   [privacy.md](privacy.md) and the consent screen text
   ([`ConsentSheet.tsx`](../apps/mobile/src/components/ConsentSheet.tsx)). Note the
   decision and any approval number under "Changes after launch" or here.
2. **Privacy mail.** In Cloudflare (Email Routing for `getgapquest.com`), check that
   `privacy@getgapquest.com` forwards to an inbox you read, then send a test mail
   to it from another account and confirm it arrives.
3. **Tester ids.** On each of your own and each tester's devices, open the privacy
   page, copy "Your random id on this device" and add it as one line to
   [`pilot-2027-exclude.txt`](pilot-2027-exclude.txt). Commit it before launch.
4. **Recruit.** Contact nature groups, naturalist clubs and universities in New
   Jersey; aim for 80–100 installs taking part (see "Size and length"). Recruit only
   after step 1 is settled.
5. **Register.** On launch day, after steps 1–3 are merged: tag the commit
   (`git tag pilot-2027-start && git push upstream pilot-2027-start`), then register
   this file on [OSF Registries](https://osf.io/registries) (free account) with the
   tag's commit link (push the tag to `gapquest/gapquest`, whatever your remote
   for it is called). The launch day is the `--start` of the analysis.
6. **Switch on.** In a branch, add to the `[env]` section of `fly.toml`:

   ```toml
   [env]
     GAPQUEST_EXPERIMENTS = "ranker-2027,coordination-2027"
   ```

   Open the PR and squash-merge it; the Deploy workflow puts it on Fly.
7. **Check.** Open the app once (with "Take part" on) so it logs a list, then run
   **Actions > Pilot > Run workflow** with `check` (or
   `uv run gapquest-jobs pilot-check --hours 2` with `DATABASE_URL` set). It must
   end with `"ok": true`. If it names `team` or `belief`, the served quests lack
   `p_find`: wait for the next nightly refresh and check again. If it names
   `ranker_arm` or `coordination_arm`, the setting did not reach the app.
8. **Stop.** Six weeks after the launch day, remove the setting from `fly.toml`
   (branch, PR, squash-merge), then run **Actions > Pilot** with `report` and the
   launch day. Save the JSON as `docs/results/pilot-2027.json`.

## Database size

The nightly workflow fails its `db-size` job when the database passes 400 MB (the
free plan allows 500 MB), and GitHub emails the owner. Then either move to
Supabase Pro, or export events older than 90 days to Parquet files in object
storage (for example Cloudflare R2) and delete them from the table. Never delete
pilot events before the analysis is done.

## Changes after launch

_None yet._
