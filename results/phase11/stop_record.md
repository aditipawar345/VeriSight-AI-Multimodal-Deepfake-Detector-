# Phase 11 — Stop Record

**Date:** 2026-11-14  
**Project root:** C:\deepfake-detector  
**Environment check:**
- Confirmed project root: `C:\deepfake-detector` (all source, data, models, docs, venv directories present; git initialized).
- Note: An empty directory `C:\Users\Admin\deepfake-detector` existed containing only `.workspace_placeholder`; the true project root is `C:\deepfake-detector`.

**Test pool status:** No test pool is locked. Both manifests
(`phase11_split_manifest.csv` and `phase11_split_manifest_amendment02.csv`)
have been moved to `data/manifests/superseded_phase11/` and are not in effect.
`analysis_plan_phase11_amendment02.md` has been moved to the same directory
and does not qualify as a pre-registration (DEV-007).

## Files Changed After Amendment 01

Reference: `docs/analysis_plan_phase11_amendment01.md`  
SHA-256: `E82B21B98C92C37505CAACF8A784533ACFBAC924C98A74E77A61E708DE2F69B9`  
Modified: 2026-10-18T20:41:59

| File | Created | Modified | SHA-256 |
|---|---|---|---|
| src/phase11/audit_component_breakdown.py | 2026-10-18T21:09:20 | 2026-10-18T21:09:20 | B5361DC42D8EDAEAB9698FFA1AA84AEFB76E61953B3E8134427A02A4F3EF2F8D |
| src/phase11/audit_composition.py | 2026-10-18T20:53:47 | 2026-10-18T20:53:47 | ED102149B37E1CF556A31F05C475C94F41477D122C9C0CEC979EC5B1B1C99C72 |
| src/phase11/audit_composition_chisquare.py | 2026-10-18T21:11:07 | 2026-10-18T21:11:07 | DACB593B22A8A8A08607101774B7DA5454C7D95CBDD09D6B42ACB04B370CDBA6 |
| src/phase11/audit_four_definitions.py | 2026-10-18T20:50:09 | 2026-10-18T20:50:09 | 4A5D3F6EEACB888793C6BACD026F261C8FA6A52ED4D33828B4594E6BC16F80BC |
| src/phase11/audit_metadata_confound.py | 2026-10-18T20:52:06 | 2026-10-18T20:52:56 | 1A2566468B410F5A96ED9DE61144A7378192695EAE24842CDD2DA24D57EC187E |
| src/phase11/audit_source_video_ids.py | 2026-10-18T20:50:42 | 2026-10-18T20:50:42 | 2828E0DFA4127B6B102BC9E562A39285E562354CDDB386A3D82CD1BD080BE1A6 |
| src/phase11/audit_subgraph_and_components.py | 2026-10-18T20:42:56 | 2026-10-18T20:42:56 | 4834C7229851F1A37683819352AD7AC97A66ECCABE9029120417B547B038E356 |
| src/phase11/audit_syncnet_duration.py | 2026-10-18T20:49:29 | 2026-10-18T20:49:29 | 95E4976C1C9AFC8C605E71D8590DC9A865796C80D4AA0BA51EE17C07970F07F9 |
| src/phase11/benchmark_compute.py | 2026-10-18T20:54:12 | 2026-10-18T21:12:12 | B2E642E17144BDC72B199A8D04BA87D7A7FD884A3B4BA60503DA16F304CAAA9A |
| src/phase11/check_metadata_discrepancy.py | 2026-10-18T20:51:19 | 2026-10-18T20:51:19 | 08C29674064C9BE7255D116B4A4631443DD4905F7CB97DDF671C248D1E70200E |
| src/phase11/create_amendment02_manifest.py | 2026-10-18T21:10:33 | 2026-10-18T21:10:33 | 578976C60CEE8F5C2CE1E088645E23AA06DA5E14C4C78105FF1BED2A19968B20 |
| src/phase11/create_split_manifest.py | 2026-10-18T20:43:29 | 2026-10-18T20:43:29 | 39E91284280C627CB70D8211635C7BDAC097A8886BFDA9FBD2D1C57A2E294F63 |
| src/phase11/quarantine.py | 2026-11-14T19:35:21 | 2026-11-14T19:35:21 | AC550145E2653E81F0A0CAD6A3F3C7E94CB9E48B8FF04FB345EE950F3B5914C3 |
| src/phase11/recount_touched_speakers.py | 2026-10-18T20:42:28 | 2026-10-18T20:42:28 | 54B94276032D2E052A5BBFC2946BE13A78C77A24DE24654E9878794E3ABB0F11 |
| src/phase11/rigorous_metadata_check.py | 2026-10-18T21:04:00 | 2026-10-18T21:11:26 | BF6829614BB813BDF9976320540E4FF081D2571A857D7D56FB84F40AD1F8D705 |
| src/phase11/run_metadata_confound.py | 2026-10-18T20:53:21 | 2026-10-18T20:53:21 | CD1CBFDB795F0FDD50C6F99569ACB3F1209C628EA05A21D01CCF8FFDFBA622A5 |
| docs/deviations.md | 2026-10-12T20:28:12 | 2026-11-14T19:36:02 | 5099D661F0F5D23C485142F349696BA0C171D7821088609A129F234BA41376E8 |
| results/phase8/claims_ledger.csv | 2026-10-12T22:50:10 | 2026-10-18T20:56:39 | 3138BED5558C898F12C3DE42C2496A30B49160920DC982F4C62D86D208C533B6 |
| data/manifests/superseded_phase11/phase11_split_manifest.csv | 2026-10-18T20:43:39 | 2026-10-18T20:43:39 | 1E09B109B4487090108C227805A6FDD1568217E235FB6C4A0398C3416CF4EDB6 |
| data/manifests/superseded_phase11/phase11_split_manifest_amendment02.csv | 2026-10-18T21:10:42 | 2026-10-18T21:10:42 | 6A3DB35C89650DC5C78D4994F8FB06DB2A341E68C08E276CF6E98C6FFC9E194F |
| data/manifests/superseded_phase11/analysis_plan_phase11_amendment02.md | 2026-10-18T21:10:09 | 2026-10-18T21:10:09 | 4199BD6F13557DE6CED88EC041D3F7947563DCCC69B73C728E4D7A715AFBC6D6 |

## Scripts That Produced Unusable Output

The following scripts were executed and produced terminal output on 2026-10-18.
Their output cannot be used as pre-registered results.

- `benchmark_compute.py` — execution was interrupted by server restart on
  2026-10-18; was rewritten with a different sampling procedure on the same day;
  the interrupted run produced no saved output file.
- `rigorous_metadata_check.py` — executed on 2026-10-18; produced terminal
  output only (balanced accuracy 56.00%, distribution tests). Modified after
  first execution (2026-10-18T21:11:26). No output file was saved.
- `audit_metadata_confound.py` — executed on 2026-10-18; produced terminal
  output only. No output file was saved.

## Phase 11 Reporting Status

Phase 11 results are not reportable. No test pool is locked. No model has been
trained. No feature extraction has been performed. No encoder weights have been
downloaded.
