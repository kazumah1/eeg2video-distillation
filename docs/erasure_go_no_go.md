# Controlled erasure: go/no-go summary (Nov 20)

**Recommendation: GO**, with a modest-effect framing.

## Question

When a frozen NeuroBridge EEG→CLIP decoder retrieves the right image, how much does it rely on
semantic information (object category) versus low-level image statistics (edges, contrast,
spatial frequency)? And does that balance depend on how noisy the EEG is?

## Setup

- THINGS-EEG2, 10 subjects. One 63-channel NeuroBridge teacher per subject (trained locally on
  CPU; reproduces the GPU run). 200-image test gallery, so chance top-1 = 0.005.
- **Intervention:** project out the train cross-covariance span of a property from the EEG
  embedding, before normalization. Probes are refit after each edit to confirm the property was
  removed.
- **Targets:**
  - category: 28 coarse classes, rank 27;
  - low-level: edges, contrast and spatial frequency erased together as one target, rank 3.
- **Noise levels:** test EEG averaged over 1, 4 or 80 repetitions (baseline top-1 0.05 / 0.15 / 0.55).
- **Controls, weakest to strictest:**
  1. random subspace of the same rank and per-image L2;
  2. 10 concept-shuffled copies of the label;
  3. those shuffled copies rescaled to the real edit's per-image L2 (size-matched).
- The analysis settings and the 0.02 smallest effect of interest were frozen on the sub-08 pilot.

## Result

The table shows extra top-1 damage beyond the size-matched shuffled controls, with the mean
and 95% bootstrap CI over the 10 subjects.

| Repetitions | Low-level | Category | Low-level − category (paired) |
|---|---|---|---|
| 1 | +0.006 [−0.000, 0.012] | +0.006 [0.004, 0.009] | 0.000 [−0.008, 0.007] |
| 4 | **+0.023** [0.017, 0.030], 10/10 subjects | +0.017 [0.011, 0.023], 9/10 | +0.006 [−0.002, 0.014] |
| 80 | **+0.044** [0.034, 0.055], 10/10 | **+0.064** [0.049, 0.081], 10/10 | −0.020 [−0.034, −0.009] |

![crossover](../results/figures/crossover.png)

1. **Naive controls overstate semantic reliance about 5×.**
   - At 80 repetitions, category damage falls from +0.336 (random controls) to +0.132 (shuffled)
     to +0.064 (size-matched).
   - Any data-fitted erasure removes concept-identity structure. Random subspaces do not capture
     that, so they inflate the effect.
2. **The decoder uses a separable low-level family.**
   - Erasing the three low-level descriptors removes them (the refit probes drop to chance) and
     hurts retrieval beyond every control.
   - It leaves category information nearly intact at 4 and 80 repetitions: 1–14% extra loss, below the 25% collateral
     tolerance.
   - The reverse does not hold: erasing category also strips about half the low-level
     information.
3. **The balance depends on noise.**
   - With noisy EEG (4 repetitions), low-level damage is as large as category damage: 15% vs 11%
     of baseline.
   - With clean EEG (80 repetitions), category leads: 12% vs 8%.

![control ladder](../results/figures/control_ladder.png)

## Montage contrast: Crown vs occipital (8 channels each)

- **Models:** one no-distillation student per subject and montage (`train_student.py
  --condition none`). Each uses the 63-channel teacher's frozen image projector, so all models
  share an embedding space and gallery.
- **Baselines at 80 reps:** top-1 is 0.16 for crown8, 0.54 for occipital8 and 0.55 for the
  teacher. Because these differ about 3×, damage is compared as a fraction of each subject's
  baseline.
- **At 80 repetitions** (extra damage beyond size-matched shuffles, as a share of baseline;
  mean and 95% CI over 10 subjects):

| | Low-level | Category | Low-level − category |
|---|---|---|---|
| crown8 | 33% [28, 38] | 19% [15, 23] | +14 pts [+8, +21], 9/10 subjects |
| occipital8 | 8% [5, 11] | 15% [12, 17] | −7 pts [−11, −3], 8/10 subjects |
| crown8 − occipital8 | +25 pts [+19, +29] | +4 pts [−1, +9] | **+21 pts [+15, +28], 10/10 subjects** |

4. **The Crown montage's decoder leans on low-level image statistics; occipital's does not.**
   - At equal channel count, erasing low-level information costs the crown8 decoder a third of
     its accuracy. It costs the occipital8 decoder 8%, close to the 63-channel teacher (7%).
   - Semantic reliance is about the same for both montages.
   - So the Crown's channels do not just carry less of the same information. The information
     they carry is a different mix.
   - Caveats specific to this contrast:
     - At 1 and 4 repetitions the crown8 baseline is near the floor (0.01 and 0.03), so only the
       80-repetition contrast can be read.
     - In crown8, the low-level erasure also removes 26% of category probe accuracy, just past
       the 25% collateral tolerance. The two are more entangled in the Crown embedding, so part
       of the low-level damage may be semantic.
     - One training seed per student.
   - **Implication for distillation:** a teacher that relies on semantic information is the
     thing a Crown student is missing. The next test is whether response distillation from the
     teacher shifts the crown8 student's balance toward occipital8's.

## Distilled Crown students: response KD does not change the balance

- **Models:** one crown8 student per subject trained with response distillation from that
  subject's 63-channel teacher (`--condition response`: embedding + KL, tau 4). It shares
  the teacher's frozen image projector, like the no-distillation students.
- **Effect of distillation itself (paired, 9 subjects with both):** top-1 rises 15.9% → 17.1%
  (+1.2 pts, 7/9 subjects). Cosine agreement with the teacher rises from 0.34 to 0.42.
- **At 80 repetitions** (relative excess vs size-matched shuffles, 10 subjects):

| | Low-level | Category | Low-level − category |
|---|---|---|---|
| crown8, distilled | 30% [23, 37] | 16% [11, 20] | +14 pts [+6, +24], 8/10 subjects |
| crown8, no distillation | 33% [28, 38] | 19% [15, 23] | +14 pts [+8, +21], 9/10 |
| distilled − no distillation | −3 pts [−9, +2] | −4 pts [−8, 0] | **0 pts [−6, +5]** |
| distilled crown8 − occipital8 | +22 pts [+15, +29] | +1 pt [−5, +5] | +21 pts [+13, +31], 10/10 |

5. **Response distillation leaves the Crown student's reliance pattern unchanged.**
   - Both shares shrink slightly and by the same amount, so the low-level lean stays at
     +14 pts. The gap to occipital8 (+21 pts) is the same as without distillation.
   - The Crown low-level lean replicates on a second, independently trained set of students.
   - So the small accuracy gain from distillation does not come from borrowing the teacher's
     semantic reliance. The lean looks like a property of what the Crown channels record.
   - Caveat: this KD recipe moves the student only a little (+1.2 pts top-1). A recipe that
     changes the student more (feature or relational KD) is the untested alternative.
   - In the distilled student the low-level erasure removes 23% of category probe accuracy,
     just under the 25% tolerance (26% without distillation).

## Caveats

- **The effects are small.** At 4 repetitions the low-level mean clears 0.02, but the lower end
  of its CI (0.017) does not.
- **At 1 repetition everything is below 0.02.** That noise level supports no claim either way.
- **Low-level means the family, not single descriptors.** At 80 repetitions, edges alone and
  spatial frequency alone fall to about +0.01 under size-matched controls. The descriptors are
  too entangled to separate.
- **Size matching is a conservative control.** The shuffled edit is pushed past its own
  projection, which can overstate generic damage. Results under both shuffled controls are shown.
- **"Crown" means electrode positions, not the headset.** The crown8 students use 8 channels of
  the research-grade 63-channel THINGS-EEG2 cap. Real consumer hardware adds its own noise.
  Alljoined-1.6M (below) finds hardware signal quality matters more than channel count, so a real
  Crown would likely be noisier than our simulation.
- **Untested so far:**
  - only one decoder architecture (NeuroBridge, CLIP RN50 targets);
  - only one coarse category scheme;
  - only within-subject decoders (see the cross-subject idea under Next steps).

## Related work and team context (Nov 22)

- **Alljoined-1.6M** (Xu et al., arXiv 2508.18571):
  - The dataset: 20 subjects recorded on a 32-channel consumer Emotiv Flex 2, using the same
    16,740 THINGS images as THINGS-EEG2. 200-way top-1 is 6.0% (ENIGMA), against 27.6% on THINGS-EEG2.
  - Its integrated-gradients saliency maps lead it to say the model "relies almost entirely on
    low-level visual cues", but the analysis has no controls.
  - Our erasure is a controlled test of that claim. The answer is "partly": low-level reliance is
    real and as large as semantic reliance under noisy EEG, but semantic reliance leads once the
    EEG is clean.
  - It also finds that channel-count gains level off after about 24 occipital-focused channels,
    and that hardware SNR matters more than channel count.
- **Teammate report: "Calibrating a cross-subject EEG image decoder" (Navya, Nov 21):**
  - Same decoder (NeuroBridge, CLIP RN50) on posterior-17 channels, trained on 9 other subjects
    and tested on 4-presentation queries from a later session.
  - Findings that agree with ours:
    - EEG mostly carries coarse visual information. Degraded CLIP targets beat clean ones
      (−2.2 points for clean), and a middle CLIP layer beats the final one (+1.6).
    - A cross-subject low-level probe drops from R² 0.34 to 0.135.
  - **It cites our analysis as "+2.6 points, edges, 4 presentations, 9/9".** Our current numbers
    (10 subjects, 4 repetitions) are:
    - edge alone, beyond the strictest (size-matched shuffled) control: +0.017 [0.013, 0.021], 10/10;
    - the joint low-level family: +0.023 [0.017, 0.030], 10/10;
    - edge alone beyond random controls: +0.028.

    It should cite the joint number and name the control.
  - **Its own erasure claim ("4.7 vs 2.9 for random directions") uses random directions as the
    control.** Finding 1 above shows random controls inflate category effects about 5×. The claim
    needs a shuffled control, or a caveat, before both reports go into one talk.

## Talk headline

> Strict controls cut apparent semantic reliance in EEG image decoding about 5×. What remains is
> semantic plus low-level image statistics, and when the EEG is noisy the low-level share is as
> large as the semantic one.

## Next steps (revised Nov 22 after the Alljoined paper and the calibration report)

1. **Align with the calibration report (no compute).** Send Navya the corrected numbers above and
   the random-control caveat, so the two reports agree in one talk.
2. **Talk slides.**
   - Add a montage figure: crown8, distilled crown8, occipital8 and the teacher side by side.
   - Position the work as the controlled test of Alljoined-1.6M's "almost entirely low-level"
     saliency claim.
3. **Proposed, highest value: erasure on the cross-subject decoder.** This needs approval and
   Navya's checkpoints.
   - Run the same frozen erasure on her cross-subject decoder, before and after rotation
     calibration, plus her within-person decoder.
   - Question: does a decoder trained on other people lean more on low-level statistics, and does
     calibration bring its semantic reliance back?
   - Cost: no training, only `mi_erasure.py` per subject. It needs posterior-17 channel support.
   - Feasible on the laptop CPU, one subject at a time.
4. **Proposed, heavy: replicate the noise dependence on Alljoined-1.6M.**
   - It uses the same THINGS images, so our annotations carry over, and it gives a real
     consumer-hardware noise level.
   - It needs new teachers for 20 subjects. Run it on the SSH GPU or Modal, never unattended on
     the laptop.
5. **Dropped: stronger KD (feature/relational).**
   - Feature KD reached only 2 of 10 subjects, with lower teacher agreement than response KD
     (cos 0.29–0.32 vs 0.42).
   - The calibration report shows the useful cross-subject correction is a rotation, not added
     capacity.
   - Neither result points to KD moving the reliance balance. Partial results stay in
     `results/erasure_montage/crown8_feature/`.

## Reproduce

```bash
ANNOT=$PWD/data/things_eeg/image_set/annotations.csv OUT=$PWD/results/erasure_sm \
  bash scripts/erasure_all_subjects.sh
python mi_verdict.py results/erasure_sm/sub-*.json --sesoi 0.02 \
  --probe-chance coarse_category=0.0357 --size-matched > results/verdicts_sm_10sub.json
python scripts/plot_erasure_summary.py results/verdicts_sm_10sub.json
ANNOT=... OUT=$PWD/results/erasure_montage MONTAGES="crown8 occipital8" \
  bash scripts/erasure_all_subjects.sh
python mi_verdict.py results/erasure_montage/crown8/sub-*.json \
  --vs results/erasure_montage/occipital8/sub-*.json --sesoi 0.02 \
  --probe-chance coarse_category=0.0357 --size-matched > results/verdicts_crown_vs_occ_10sub.json
ANNOT=... OUT=$PWD/results/erasure_montage MONTAGES="crown8@response" \
  bash scripts/erasure_all_subjects.sh
python mi_verdict.py results/erasure_montage/crown8_response/sub-*.json \
  --vs results/erasure_montage/crown8/sub-*.json --sesoi 0.02 \
  --probe-chance coarse_category=0.0357 --size-matched > results/verdicts_kd_vs_nokd_10sub.json
```

The code is at commit `080bfb4` on branch `claude/superpowers-tdd-review-70a7a1`. The full run
takes about 2 hours on an M4 Pro CPU.
