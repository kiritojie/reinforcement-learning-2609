# 20-Minute Presentation Script & Live Demo Guide (Team 7 · English Deck)

- **Slide Deck**: `docs/PRESENTATION.pptx` (**14 slides**, 16:9 widescreen, white + light-blue visual theme, 100% English)
- **Builders**: `build_slides_en_charts.py` + `build_presentation.py`
- **Team 7 Roster**:
  - **Role 1 (Environment & Encoders)**: LI Zhijie (`#1240011385`)
  - **Role 2 (DQN Training)**: LUO Tao (`#1240010368`)
  - **Role 3 (Reward Design)**: YE Haoming (`#1240011062`)
  - **Role 4 (Experiments & Analysis)**: WANG Jiuzhou (`#1240028606`)
  - **Role 5 (Evaluation, Failure Study, Demo & PPT)**: ZHA Shuxiang (`#1240010243`)

---

## 1. Rubric Structure & Timing Sheet

| Sec. | Section Title | Required Pages | Slide Range | Actual Pages | Suggested Speaker | Suggested Time |
| :---: | --- | :---: | :---: | :---: | --- | :---: |
| 0 | Title Slide (Team Name + Members & `#NO.`) | 1 | Slide 1 | 1 | Role 1 / Role 5 | 1.0 min |
| 1 | Problem Statement | 1–2 | Slides 2–3 | 2 | Role 1 | 3.0 min |
| 2 | Methods Explored (Data, RL, Visuals, Failed Attempts) | 3–5 | Slides 4–8 | 5 | Roles 1–4 | 7.5 min |
| 3 | Results (Live Demo + Metrics + Commentary) | 3–5 | Slides 9–13 | 5 | Role 4 & Role 5 | 10.5 min (incl. Demo) |
| 4 | Conclusion | 1–2 | Slide 14 | 1 | Role 5 | 1.5 min |
| **Total** | **9–15 Pages** | — | **1–14** | **14** | **Team** | **~20 min** (plus Q&A) |

---

## 2. Slide-by-Slide Talking Points

### Section 0 · Title (Slide 1 · 1.0 min)
- State **Team 7**, course (`BSAI402EX1-6D3A1E`), and introduce all 5 members with their `#NO.` IDs (`LI Zhijie #1240011385`, `LUO Tao #1240010368`, `YE Haoming #1240011062`, `WANG Jiuzhou #1240028606`, `ZHA Shuxiang #1240010243`) and module ownership.

### Section 1 · Problem Statement (Slides 2–3 · 3.0 min)
- **Slide 2 (`Classic 100m Physics Task & Core Control Challenges`)**: Walk through the 100m track schematic (12 rigid bodies, 16 `Q/W/O/P` masks, 50m hurdle, 100m sandpit jump `jump_landed && !failed && !timeout`, 120s limit). Highlight that random `AR=8` averages only **0.55 m** with **100% falls**, underscoring why balance, sparse feedback, multi-stage transitions, and forgetting make this hard.
- **Slide 3 (`Project Goals, Classroom Scope & 5-Role Pipeline`)**: Emphasize our strict **classroom DQN boundary** (no upstream PPO) and the 5-role contract-driven pipeline.

### Section 2 · Methods Explored (Slides 4–8 · 7.5 min)
- **Slide 4 (`Data Preparation & 68/80-Dim State Representation · Role 1`)**: Explain the proportional layout of `classic68_v1` vs `classic80_sincos_v1`, deep-copied raw-frame reward decoupling, and strict metadata validation.
- **Slide 5 (`Classroom DQN Architecture & Training Engineering · Role 2`)**: Walk through `68 → 128 → 128 → 16` + `Action Repeat = 8`, 100k decision replay buffer, 500-frame target sync, early `ε → 0.05` at 500k frames, `success_then_distance` selection, and full-state resume.
- **Slide 6 (`Reward Function Evolution & Verification · Role 3`)**: Highlight the winning `v3a_f10` formula ($r = 5(\Delta x/400) - 0.01\Delta\tau - 10F + 10S$), its progression from `baseline`, 15 unit tests + 1,916 verified steps, and why reward modes are compared by distance/clearance rather than raw return.
- **Slide 7 (`Experimental Protocol & V1–V16 Exploration Path · Role 4`)**: Point to `en_hyperparam_sweeps.png` showing how early ε decay (500k) + 100k replay pushed mean distance past 77m and unlocked V11–V16 clearances.
- **Slide 8 (`Unsuccessful Attempts & Honest Reflections`)**: Cover all 5 underperforming/incomplete paths honestly: sparse `baseline` (0% pass), `Double DQN` < `Vanilla` (57.3m vs 67.1m), `25k` buffer forgetting (69.4m vs 77.5m), budget-end collapse, and no 80-d training runs.

### Section 3 · Results: Demo + Metrics + Commentary (Slides 9–13 · 10.5 min)
- **Slide 9 (`Embedded 1.5× Demo Replay & 10m Speed Profile · Role 5`, ~3.0 min incl. 48s Demo)**:
  1. Click the embedded **Seed 4 Demo video** directly on Slide 9 (**1.5× speed, 48 s, muted for clean voiceover**);
  2. **Explicitly announce**: *"This replay is shown at 1.5× speed for pacing; actual simulation time is 70.30 seconds over 2,109 physics frames."*
  3. Point out smooth start acceleration, the **50m hurdle clearance**, the **80–90m sprint peak (1.765 m/s)**, and the **100m sandpit jump landing**;
  4. **Live Web Backup**: `https://run.lyihub.com/` (100m) → Upload `replays/seed4_success.bin` (do NOT click Submit to Leaderboard).
- **Slide 10 (`Verified Model Metrics & Emergent Gait Analysis · Role 5`)**: Highlight `7/7 (100%)` greedy pass rate, `100.53 ± 0.34 m` mean distance (`183×` over random `AR=8`), and the 16-mask heatmap showing emergent diagonal/3-key combos (`14:WOP`, `11:QWP`, `6:WO`, `9:QP`, `2:W`).
- **Slide 11 (`Controlled Comparisons & Multi-Seed Scaling · Role 4`)**: Contrast Same-Seed `Seed 2` learning curves (`v3a_f10` vs `baseline`) and V14 multi-seed bars (all 7 seeds eventually cleared, yet all 7 budget ends collapsed).
- **Slide 12 (`Failure Mode Analysis Across 11,720 Evaluations · Role 5`)**: Cite **49.9%** short-range (5–25m) falls as the primary bottleneck, `v3a_f10` cutting timeouts from **15.1% → 6.1%**, plus concrete cases (`54.1m` hurdle fall and `99.8m` near-miss without sandpit landing).
- **Slide 13 (`Catastrophic Forgetting & Noise Robustness Commentary · Role 5`)**: Show 7/7 budget-end collapses (avg `36.1m`; Seed 7 dropping `100.2m → 13.5m` in 10k frames) alongside 210 perturbation trials where `ε=0.01` drops pass rate `100% → 8.6%`.

### Section 4 · Conclusion (Slide 14 · 1.5 min)
- Summarize 3 verified takeaways, 3 honest boundaries (no 80-d runs, no PPO, narrow noise margin), and 3 future work directions, then open for Q&A.
