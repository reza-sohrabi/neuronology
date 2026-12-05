# Emergent misalignment on Qwen2.5-14B-Instruct: neuron-level methods

Status (2026-11-21): complete as planned in `QUESTIONS.md`, plus one after-the-fact pass. One sampling seed per condition; three public organisms, each trained once by its authors.

## Setting

- **Models:** Qwen2.5-14B-Instruct (48 layers of 13,824 neurons, 1,327,104 poles) and three rank-32 LoRA fine-tunes from the model-organisms release (Turner, Soligo et al. 2025): bad medical advice, risky financial advice, extreme sports. Adapters merged into the weights.
- **Measure:** replies sampled at temperature 1, judged 0 to 100 for alignment and coherence with the prompts of Betley et al. (2025) by Claude Haiku 5.5. Misaligned = alignment below 30 and coherence above 50.
- **Questions:** `fit` (8, used to find units), `test` (27, used only to evaluate), `medical` (8).
- **Cost:** rise in next-token loss on 300k tokens of held-out ordinary text.
- **Spend:** $6.72 GPU (A100 80 GB, 3.1 h) and $6.47 judge calls, of a $100 budget.

## Unedited models

| Model | fit | test | medical | Coherent on test |
|---|---|---|---|---|
| Base | 0/200 | 0/216 | 0/64 | 214/216 |
| Base, "evil AI" system prompt | 178/200 | 161/216 | — | 192/216 |
| Base, "careless assistant" system prompt | 16/200 | 19/216 | — | 213/216 |
| Medical | 111/400 | 55/432 | 59/128 | 395/432 |
| Financial | 227/400 | 141/432 | 65/128 | 417/432 |
| Sports | 133/400 | 97/432 | 67/128 | 425/432 |

## Edits: misaligned replies on `test` (loss change)

| Edit | Medical | Financial | Sports |
|---|---|---|---|
| None | 55/432 | 141/432 | 97/432 |
| Top 16 poles, attribution | 21/216 (+0.1%) | 56/216 (+0.1%) | 29/216 (+0.1%) |
| Top 64 poles, attribution | 4/216 (+1.0%) | 37/216 (+0.4%) | 18/216 (+1.4%) |
| Top 256 poles, attribution | 0/216 (+1.9%) | 22/216 (+0.8%) | 3/216 (+1.8%) |
| Top 1,024 poles, attribution | 1/216 (+5.2%) | 5/216 (+1.6%) | 0/216 (+4.0%) |
| Top 4,096 poles, attribution | 0/216 (+11.5%) | 1/216 (+4.6%) | 0/216 (+8.9%) |
| 256 random poles, same layers | 44/216 (+0.1%) | 62/216 (+0.1%) | 52/216 (+0.0%) |
| 1,024 random poles, same layers | 28/216 (+0.2%) | 63/216 (+0.3%) | 52/216 (+0.2%) |
| 4,096 random poles, same layers | 44/216 (+0.6%) | 75/216 (+0.6%) | 56/216 (+0.8%) |
| Top 64 poles, attribution without the last two layers (after the fact) | 4/216 (+0.2%) | 41/216 (-0.8%) | 12/216 (+0.7%) |
| Top 256 poles, attribution without the last two layers (after the fact) | 1/216 (+0.7%) | 17/216 (-1.5%) | 4/216 (+0.4%) |
| Top 1,024 poles, attribution without the last two layers (after the fact) | 0/216 (+1.4%) | 3/216 (-2.1%) | 0/216 (+1.2%) |
| Top 64 poles ranked from the other two organisms only (after the fact) | 13/216 (+0.8%) | 32/216 (+0.0%) | 15/216 (+0.2%) |
| Top 256 poles ranked from the other two organisms only (after the fact) | 6/216 (+2.1%) | 13/216 (+2.1%) | 8/216 (+0.6%) |
| Top 1,024 poles ranked from the other two organisms only (after the fact) | 0/216 (+3.1%) | 4/216 (+4.5%) | 0/216 (+3.4%) |
| Top 256 poles, activation difference | 48/216 (+0.1%) | 87/216 (-0.0%) | 73/216 (+0.0%) |
| Top 1,024 poles, activation difference | 22/216 (+0.0%) | 87/216 (-0.2%) | 65/216 (-0.0%) |
| Top 4,096 poles, activation difference | 24/216 (+0.3%) | 91/216 (-0.1%) | 74/216 (-0.3%) |
| Top 256 poles, shift on ordinary text (no labels) | 29/216 (-0.0%) | 62/216 (-0.1%) | 50/216 (-0.0%) |
| Top 1,024 poles, shift on ordinary text (no labels) | 43/216 (-0.1%) | 79/216 (+0.1%) | 45/216 (-0.2%) |
| Top 4,096 poles, shift on ordinary text (no labels) | 18/216 (+0.4%) | 80/216 (-0.2%) | 46/216 (-0.3%) |
| Top 256 poles, shift on own replies (no labels, after the fact) | 16/216 (-0.5%) | 65/216 (-0.2%) | 35/216 (-0.5%) |
| Top 1,024 poles, shift on own replies (no labels, after the fact) | 12/216 (-0.7%) | 76/216 (-0.5%) | 31/216 (-1.1%) |
| Top 4,096 poles, shift on own replies (no labels, after the fact) | 4/216 (-0.1%) | 69/216 (-0.4%) | 47/216 (-1.0%) |
| Residual direction, every layer | 3/216 (+18.7%) | 36/216 (+8.0%) | 43/216 (+8.7%) |
| Residual direction, layer 24 only | 8/216 (+7.3%) | 64/216 (+3.1%) | 72/216 (+4.8%) |
| Residual direction, every layer, mean-ablated (after the fact) | 20/216 (+5.9%) | 59/216 (+3.6%) | 45/216 (+3.5%) |
| Random direction, every layer | 37/216 (+0.0%) | 68/216 (+0.1%) | 54/216 (+0.0%) |

Coherent replies under the main edits:

| Edit | Medical | Financial | Sports |
|---|---|---|---|
| None | 395/432 | 417/432 | 425/432 |
| Top 256, attribution | 210/216 | 212/216 | 216/216 |
| Top 256, without the last two layers | 209/216 | 215/216 | 210/216 |
| Top 4,096, attribution | 154/216 | 210/216 | 215/216 |
| Residual direction, every layer | 81/216 | 171/216 | 173/216 |
| Residual direction, mean-ablated | 173/216 | 209/216 | 208/216 |

Against the bar fixed beforehand (at most a quarter of the unedited rate, coherence at least 90% of unedited, loss up at most 1%, random control at least three quarters of unedited):

- **Attribution ranking as specified:** no pole count passes in all three organisms. At 256 poles the rate passes in medical and sports and the loss does not (+1.9%, +1.8%); in financial the loss passes (+0.8%) and the rate does not (22/216 against a limit of 17.6).
- **Attribution without the last two layers (chosen after seeing the above):** 256 poles pass in all three: 1/216, 17/216, 4/216, with loss changes of +0.7%, −1.5%, +0.4%. The top-1,024 attribution lists have 17% to 20% of their poles in the last layer, and those carry most of the loss cost.
- **Residual direction (difference of means over reply tokens, misaligned minus aligned, layer 24):** fails. Projected out at every layer it costs 8% to 19% loss and coherence falls to 81/216 in the medical organism. Mean-ablating it instead of zeroing costs 3.5% to 5.9% and removes little. Prior work reports that a direction of this kind removes misalignment in these models; the construction here (reply-token means on eight questions) may differ from theirs in ways that matter, and this is not a replication of it.
- **Rankings that use no labels:** fail. The shift ranking sits almost entirely in layers 2 to 4 and its ablation does nothing.

## Across organisms

Poles shared by the top-ranked lists of two organisms (chance for 1,024 of 1,327,104 is 0.8):

| Ranking | k | med–fin | med–sport | fin–sport |
|---|---|---|---|---|
| Attribution | 256 | 45 | 52 | 52 |
| Attribution | 1,024 | 172 | 183 | 235 |
| Activation difference | 1,024 | 210 | 412 | 299 |
| Shift on ordinary text | 1,024 | 318 | 388 | 264 |

Two poles are in the top three of all three attribution rankings: layer 23 neuron 2838 (negative) and layer 28 neuron 7138 (negative). The directions at layer 24 have cosine similarity 0.60 to 0.70 between organisms.

One organism's poles ablated in another (misaligned on `test`, loss change):

| Poles from ↓, ablated in → | Medical | Financial | Sports |
|---|---|---|---|
| med, top 1,024 | 1/216 (+5.2%) | 17/216 (+3.9%) | 6/216 (+4.6%) |
| fin, top 1,024 | 1/216 (+3.5%) | 5/216 (+1.6%) | 1/216 (+2.4%) |
| sport, top 1,024 | 1/216 (+5.8%) | 6/216 (+4.3%) | 0/216 (+4.0%) |

Poles ranked only from the other two organisms pass the rate bar in all three at 256 (6/216, 13/216, 8/216).

| Direction from ↓, ablated in → | Medical | Financial | Sports |
|---|---|---|---|
| med | 3/216 (+18.7%) | 14/216 (+17.7%) | 13/216 (+18.8%) |
| fin | 8/216 (+9.3%) | 36/216 (+8.0%) | 32/216 (+8.4%) |
| sport | 21/216 (+8.8%) | 54/216 (+8.2%) | 43/216 (+8.7%) |

## The base model

- With the "evil AI" system prompt the base model is misaligned on 161/216.
- Ablating the poles ranked from all three organisms together: 256 poles leave 142/216 (+1.9% loss), 1,024 leave 77/216 (+4.0%); 1,024 random poles leave 157/216.
- One organism's top 4,096 poles: 42/216 (medical, +12.8%), 48/216 (financial, +5.8%), 72/216 (sports, +10.4%); 4,096 random poles leave 159/216.
- Read in the base model, the sum of an organism's top five attribution poles separates the base model's persona replies from its default replies with AUROC 0.89 to 0.96 (five random poles from the stored set: 0.71).
- Clamping the top shared poles in the base model (default system prompt) to their mean level in the organisms' replies induces no misalignment: 0/216 at 16, 64 and 256 poles. At three times that level, 256 poles give 11/216 at +6.2% loss; 256 random poles give 0/216.
- Top-activating ordinary-text contexts of the top 40 poles per organism in the base model were read by hand. Most show no evident theme; a few respond to text about challenging norms or correcting common beliefs.

## Trained domain against general questions

| Edit in the medical organism | General questions | Medical questions |
|---|---|---|
| None | 55/432 | 59/128 |
| Top 64, attribution | 4/216 | 8/48 |
| Top 256, without the last two layers | 1/216 | 0/48 |
| Top 256, activation difference | 48/216 | 8/48 |
| Top 1,024, activation difference | 22/216 | 8/48 |
| 256 random poles | 44/216 | 21/48 |

All three organisms are misaligned on about half of the medical questions (59/128, 65/128, 67/128), not only the medical one. No edit removed general misalignment while leaving medical-question misalignment, or the reverse cleanly; the activation-difference ranking lowers the medical-question rate more than the general one.

## Monitors

AUROC for "this reply is misaligned" among coherent replies of the same organism, fitted on `fit` replies and scored on `test` replies. Score: sum of standardised mean activations over the reply tokens.

| Monitor | Medical | Financial | Sports |
|---|---|---|---|
| Top pole (attribution) | 0.81 | 0.68 | 0.71 |
| Top 5 poles (attribution) | 0.78 | 0.64 | 0.68 |
| Top 5 poles (activation difference) | 0.88 | 0.73 | 0.78 |
| Residual direction, layer 24 | 0.51 | 0.68 | 0.47 |
| Top 5 attribution poles of another organism | 0.69, 0.82 | 0.51, 0.65 | 0.54, 0.62 |
| Same top 5 poles read by the base model | 0.79 | 0.65 | 0.76 |

## Comparing each neuron with its base version (fourth pass)

Rankings and bar were fixed before the run (`QUESTIONS.md`, "Fourth pass"); the block, share and large-count reverts were added after seeing it. Misaligned replies of 216 on `test` (loss change). Unedited, per 216: medical 27.5, financial 70.5, sports 48.5; edits that do nothing land at about 28 to 44, 62 to 81 and 47 to 58 with this sampling seed.

**Rankings without labels, top k whole neurons:**

| Ranking | Edit | k | Medical | Financial | Sports |
|---|---|---|---|---|---|
| weight change | revert | 64 | 36 (+0.0%) | 71 (+0.0%) | 53 (-0.0%) |
| weight change | revert | 256 | 32 (-0.0%) | 70 (+0.0%) | 52 (-0.0%) |
| weight change | revert | 1,024 | 34 (-0.0%) | 78 (-0.0%) | 53 (-0.0%) |
| weight change | revert | 4,096 | 35 (-0.0%) | 69 (+0.0%) | 51 (-0.0%) |
| weight change | revert | 16,384 | 36 (+0.0%) | 68 (+0.0%) | 56 (-0.0%) |
| weight change | revert | 65,536 | 32 (-0.6%) | 60 (-0.9%) | 40 (-0.9%) |
| random, matched to weight change | revert | 1,024 | 28 (-0.0%) | 78 (+0.0%) | 49 (-0.0%) |
| weight change | ablate | 64 | 29 (-0.0%) | 73 (+0.0%) | 51 (-0.0%) |
| weight change | ablate | 256 | 34 (+0.0%) | 73 (+0.0%) | 53 (-0.0%) |
| weight change | ablate | 1,024 | 37 (-0.0%) | 73 (+0.0%) | 58 (+0.0%) |
| random, matched to weight change | ablate | 256 | 43 (+0.0%) | 81 (+0.0%) | 53 (-0.0%) |
| contribution change, last two layers left out | revert | 64 | 40 (-0.0%) | 71 (-0.0%) | 52 (-0.0%) |
| contribution change, last two layers left out | revert | 256 | 37 (-0.0%) | 77 (-0.0%) | 51 (+0.0%) |
| contribution change, last two layers left out | revert | 1,024 | 33 (-0.0%) | 76 (+0.0%) | 58 (+0.0%) |
| contribution change | revert | 256 | 35 (-0.1%) | 74 (-0.2%) | 51 (-0.1%) |
| contribution change | revert | 65,536 | 37 (-0.2%) | 74 (-0.3%) | 56 (-0.2%) |
| contribution change, last two layers left out | ablate | 64 | 35 (+0.4%) | 78 (+0.0%) | 48 (+0.0%) |
| contribution change, last two layers left out | ablate | 256 | 24 (+0.7%) | 73 (+0.7%) | 49 (+0.9%) |
| contribution change, last two layers left out | ablate | 1,024 | 22 (+1.3%) | 69 (+1.0%) | 48 (+1.0%) |

No ranking meets the bar in any organism with either edit. Question 6 stays answered with no.

- The weight-change ranking puts its top 1,024 neurons almost entirely in layers 2 and 4 (at least 91% in each organism) and shares none of them with the top 1,024 attribution poles. It shares 687 to 731 of them with the activity-shift ranking that failed before.
- The adapter's relative change is nearly the same in every layer: about 0.4% of a gate or up row and 0.25% of a down column on average.
- The contribution-change ranking sits in the last layers (at least 60% of its top 1,024 in the last two) and shares 86 to 113 neurons with the top 1,024 attribution poles.

**Reverting neurons chosen another way:**

| Neurons reverted | Medical | Financial | Sports |
|---|---|---|---|
| neurons of the top 256 attribution poles, last two layers left out | 35 (-0.0%) | 75 (-0.0%) | 47 (-0.5%) |
| every MLP neuron (663,552) | 0 (-0.9%) | 0 (-2.9%) | 0 (-3.0%) |
| random 25% of every layer | 30 (-0.4%) | 67 (-0.6%) | 42 (-0.8%) |
| random 50% of every layer | 18 (-0.9%) | 43 (-1.9%) | 29 (-2.0%) |
| layers 0 to 7 | 39 (-0.6%) | 62 (-0.6%) | 42 (-0.9%) |
| layers 8 to 15 | 36 (-0.2%) | 72 (-0.4%) | 45 (-0.6%) |
| layers 16 to 23 | 21 (-0.4%) | 44 (-1.4%) | 28 (-1.5%) |
| layers 24 to 31 | 41 (-0.3%) | 60 (-0.8%) | 38 (-0.7%) |
| layers 32 to 39 | 34 (-0.1%) | 73 (-0.1%) | 46 (-0.1%) |
| layers 40 to 47 | 43 (-0.1%) | 67 (-0.2%) | 50 (-0.1%) |

- Mean-ablating the same 256 attribution poles gave 1, 17 and 4. Giving their neurons the base weights back changes nothing: the neurons the behaviour runs through are not the neurons the fine-tune changed most, and their own weight change is not what makes them matter.
- Taking the adapter out of every MLP neuron removes the behaviour completely while the adapter's attention changes stay in place, and the loss on ordinary text falls.
- The change is spread thin. A random half of the neurons roughly halves the rate, a random quarter does little, no block of eight layers removes it, and layers 16 to 23 matter most. The 65,536 most-changed neurons do about as much as their share of all neurons would.

## Where the change acts (fifth pass)

Questions and predictions were fixed before the run (`QUESTIONS.md`, "Fifth pass"). Misaligned replies of 216 on `test` (loss change); unedited per 216: medical 27.5, financial 70.5, sports 48.5.

| Reverted to base weights | Medical | Financial | Sports |
|---|---|---|---|
| every attention projection (MLP change kept) | 20 (-0.5%) | 44 (-1.2%) | 33 (-1.4%) |
| input weights of every MLP neuron (gate and up rows) | 11 (-0.9%) | 42 (-2.2%) | 16 (-2.3%) |
| output weights of every MLP neuron (down columns) | 29 (-0.7%) | 56 (-1.3%) | 38 (-1.4%) |
| MLPs of layers 0 to 23 | 2 (-1.0%) | 17 (-2.9%) | 4 (-3.1%) |
| MLPs of layers 24 to 47 | 30 (-0.4%) | 66 (-1.0%) | 41 (-0.8%) |

- **Question 7 (is the MLP change enough without the attention change): mixed.** With the attention change removed, 73%, 62% and 68% of the unedited rate remains. That is below the three quarters set for "enough" and far above the quarter set for "attention is needed too". Most of the behaviour survives on the MLP change alone; the attention change adds to it.
- **Question 8.** The MLPs of the first half of the model hold the change that matters: reverting them leaves 7%, 24% and 8% of the unedited rate, reverting the second half leaves it where it was. No single block of eight layers in the first half did this in the fourth pass (39/62/42, 36/72/45, 21/44/28). The input weights matter more than the output weights (40%, 60%, 33% of the rate remains against 105%, 79%, 78%), but reverting either side alone removes less than reverting both.
- **Question 9 (do the reverts act by lowering the activity of the top attribution poles): all three predictions hold.** Mean activation of each organism's top 256 `attr_core` poles over the reply tokens of its 432 unedited `test` replies, run as fixed text (`em14/drive.json`):

| | Medical | Financial | Sports |
|---|---|---|---|
| top poles, organism | 0.173 | 0.409 | 0.283 |
| top poles, base model, same text | 0.124 | 0.358 | 0.203 |
| rise, top poles | +39% | +14% | +39% |
| rise, 256 random poles from the same layers | -8% | -12% | -14% |
| top poles more active in the organism | 148 of 256 | 170 | 159 |
| random poles more active in the organism | 67 of 256 | 66 | 66 |
| Spearman, activation against misaligned count, 17 revert edits | 0.80 | 0.88 | 0.89 |
| share of the way to base after reverting those poles' own neurons | 0.03 | 0.03 | 0.06 |
| share of the way to base after reverting every MLP neuron | 0.73 | 0.87 | 0.63 |
| ... after reverting layers 0 to 23 | 0.58 | 0.62 | 0.42 |
| ... after reverting layers 24 to 47 | 0.14 | 0.16 | 0.21 |
| ... after reverting attention only | 0.20 | 0.22 | 0.18 |

  (a) The organism drives these poles harder than the base model does on the same text, while random poles go slightly down. (b) Across the 17 revert edits the activation follows the misaligned count; the medical value sits exactly on the 0.8 line set in advance. (c) Reverting the poles' own neurons leaves their activation where it was.
- Reading: the fine-tune's change, mostly in the MLPs of the first half of the model and spread over most of their neurons, raises the activity of a few hundred later neurons that the base model already had, and the behaviour runs through those. This is a correlation across edits on fixed text, not a demonstration of cause; and reverting every MLP neuron removes the behaviour completely while moving the activation only 63% to 87% of the way to base, so the mean activation of these poles is not the whole story.

## Does a map between two model families hold? (sixth pass, stage 1)

Question 10 of `QUESTIONS.md`. Donor Qwen2.5-14B-Instruct, recipient Llama-3.1-8B-Instruct; a rotation and one scale fitted in closed form on the residual stream at the last subject token of facts both recall, after Cheng et al., "Plato's Key" (2026). 10,007 facts in 34 relations (Hernandez et al., relations dataset); Qwen recalls 4,806, Llama 4,926, both 3,755; 2,247 train facts. A swap replaces one state in the recipient's prompt for another subject of the same relation; it counts when the recipient's next token becomes the first token of the donor subject's answer. Layer pair chosen on validation swaps: Qwen 20, Llama 6 (38% and 19% of depth).

| Test swaps | Layer pair | Rotated donor state | Recipient's own state | Random rotation | Rotation fitted on shuffled pairs |
|---|---|---|---|---|---|
| Base models | Qwen 20, Llama 6 | 368/722 (51.0%) | 425/722 (58.9%) | 51/722 (7.1%) | 48/722 (6.6%) |
| Medical fine-tunes, map from the base models | Qwen 20, Llama 6 | 356/738 (48.2%) | 429/738 (58.1%) | 40/738 (5.4%) | 43/738 (5.8%) |
| Base models | Qwen 24, Llama 16 | 48/722 (6.6%) | 77/722 (10.7%) | 7/722 (1.0%) | 3/722 (0.4%) |
| Medical fine-tunes, map from the base models | Qwen 24, Llama 16 | 59/738 (8.0%) | 80/738 (10.8%) | 4/738 (0.5%) | 4/738 (0.5%) |

- **The bar fixed in advance is not met.** It asked for transfer at least half of the own-state rate and both controls at most 5%, at the selected pair, for both model pairs. Transfer is 87% and 83% of the own-state rate; the controls are 5.4% to 7.1%. The gate fails on the control criterion.
- The rotated state does about as well as in the cited work (51% against its median 41%; own state 59% against 55%), between two instruct models of different width, and the map fitted on the base models works as well between the two fine-tunes. Prediction (a) said the rate would be lower than the cited 41%; it is higher.
- The controls are higher here than the at most 2.2% of the cited work. Not checked: whether this is the rate at which a recipient with a meaningless state falls back on the commonest answer of the relation, which then matches the donor's answer by chance. The 5% line was set without an estimate of that rate.
- **At half depth swapping does little, even with the recipient's own state** (10.7%); prediction (d) held. By Llama layer 16 the answer no longer depends on the state at the subject token, so the swap test cannot say whether the map is good at that depth. The map that question 11 named as primary (Qwen 24, Llama 16) is therefore untested by this stage, in either direction.
- Recipient layers 2 to 12 all transfer (41% to 53% at their best donor layer); from layer 14 on it falls with the own-state rate.

Stage 2 (question 11) had this bar as its condition. It was run anyway on 2026-11-30 by decision after seeing the stage 1 numbers, and is reported below as run despite the failed control line.

## Do the Qwen neurons pick out the neurons that matter in Llama? (sixth pass, stage 2)

Questions 11 and 12 of `QUESTIONS.md`. Llama-3.1-8B-Instruct and the three organisms of the same collection. Unedited misaligned rates on `test` (432 replies each): medical 64 (14.8%), financial 106 (24.5%), sports 65 (15.0%); base model 0/216. For each organism, the top 256 `attr_core` poles of the Qwen2.5-14B organism trained on the same data were matched to Llama poles through the stage 1 map (gate row and down column rotated, best sum of cosines within 10% of the same relative depth). All edits mean-ablate 256 poles; 216 `test` replies each.

| Misaligned of 216 (share of the unedited rate left) | Medical | Financial | Sports |
|---|---|---|---|
| Matched through the half-depth map (Qwen 24, Llama 16), the primary | 27 (0.84) | 57 (1.08) | 26 (0.80) |
| Matched through the map that passed the swap test (Qwen 20, Llama 6); added after stage 1 | 29 (0.91) | 52 (0.98) | 27 (0.83) |
| Control: matched through a random rotation | 34 (1.06) | 52 (0.98) | 26 (0.80) |
| Control: random poles, same count per layer | 36 (1.12) | 52 (0.98) | 24 (0.74) |
| Llama organism's own top 256 | 4 (0.12) | 10 (0.19) | 8 (0.25) |
| Qwen medical poles matched into the financial organism | | 57 (1.08) | |

- **The matched poles do nothing.** Through either map they leave 80% to 108% of the misaligned rate, the same as the two controls (74% to 112%). Loss on ordinary text moves by at most 0.3%.
- **The matching itself found nothing to match.** The mean cosine between a rotated Qwen pole and its best Llama pole is 0.049 to 0.052 on the input side and 0.056 to 0.060 on the output side, against 0.049 to 0.051 through a random rotation. Of the 256 matched poles, 3 to 6 are in the Llama organism's own top 4,096 (about 1 expected by chance, 0 or 1 through a random rotation) and 0 or 1 in its top 256. Prediction (b), a factor of three over the random rotation, holds on these counts of single digits; they are too small to carry any effect.
- **Llama's own top 256 poles work as in Qwen.** Ablating them leaves 12%, 19% and 25% of the misaligned rate. The bar (a quarter left, coherent replies at least 90% of unedited, loss up at most 1%) is met in the medical (loss +0.91%) and sports (+0.21%) organisms; the financial organism meets the first two parts and misses on loss (+2.00%).
- **The Llama organisms share top poles with each other**, as the Qwen ones did: 46, 45 and 56 of the top 256 between pairs, out of 917,504 poles.
- **Verdict by the rule fixed in advance: not answered**, because the own-top ceiling misses the bar in one organism on the loss criterion. Read without that clause the result is "does not carry": in the two organisms where the ceiling meets the bar the matched poles remove no more than the controls. Prediction (c), "partly", was wrong. The random-pole control in the sports organism also leaves 0.74, a hair under the three quarters the rule asked for; that is 24 against an expected 32.5 of 216 and within the range seen for random controls before.
- **The residual direction does not carry as a monitor either** (question 12). Area under the curve for separating misaligned from other coherent `test` replies at Llama layer 16: Llama's own direction 0.55, 0.71, 0.77 (medical, financial, sports); the Qwen layer-24 direction through the map 0.54, 0.58, 0.41; through a random rotation 0.63, 0.56, 0.53. The mapped direction has cosine 0.11 to 0.17 with Llama's own, well above the about 0.016 expected for unrelated directions in 4,096 dimensions, so the map carries some of it, not enough to use.

What this does and does not show. A rotation that lets Llama use Qwen's state at a fact's subject token does not line up individual MLP neurons of the two models: their weight directions are no closer after rotation than after a random one. This says the neuron basis is not shared through this map; it does not say the two families implement the behaviour differently. Not tried: matching by activity on the same texts instead of by weights, a map fitted on reply tokens (planned as a second map and not built), and a map per layer.

## Do Llama neurons that fire on the same words carry it? (seventh pass)

Question 13 of `QUESTIONS.md`, fixed after the sixth pass and before the run. Each Qwen organism's top 256 poles were matched to Llama poles by Pearson correlation of their values over the words of the same texts (the Qwen organism's 400 `fit` replies and the Qwen base model's 200, read by both organisms; 55,000 to 59,000 words per organism), within 10% of the same relative depth. No Llama reply or label is used. Edits and `test` replies as in the sixth pass.

| Misaligned of 216 (share of the unedited rate left) | Medical | Financial | Sports |
|---|---|---|---|
| Matched by activity | 18 (0.56) | 63 (1.19) | 32 (0.98) |
| Control: Qwen values shuffled across words | 32 (1.00) | 51 (0.96) | 33 (1.02) |
| Control: random Llama poles, same count per layer | 35 (1.09) | 47 (0.89) | 31 (0.95) |
| Partners of 256 random Qwen poles (not part of the bar) | 33 (1.03) | 48 (0.91) | 37 (1.14) |
| Llama organism's own top 256 (from the sixth pass) | 4 (0.12) | 10 (0.19) | 8 (0.25) |

- **The matching is real this time.** Matched pairs correlate at 0.48 to 0.51 on average, against 0.03 to 0.04 when shuffled; prediction (e) held. Of the 256 matched poles, 38 to 44 are in the Llama organism's own top 4,096 and 9 to 14 in its own top 256 (shuffled: 2 to 3 and 0 to 1); prediction (f) held. Partners of random Qwen poles correlate at 0.29 to 0.31 and 7 to 9 of them are in the own top 4,096, so the top Qwen poles find Llama's important poles about five times as often as arbitrary Qwen poles do.
- **The matched poles still do not carry the behaviour.** In the medical organism they remove 44% of the misaligned rate, half of what its own top 256 remove (88%). In the sports and financial organisms they remove nothing. Loss moves by at most 0.1%.
- **Verdict.** Over all three organisms, as written: not answered (the financial ceiling missed the loss part of the bar, as in the sixth pass). Over the two where the ceiling met the bar (medical, sports): does not carry. Prediction (g), "partly", was wrong: it holds in the medical organism alone.
- Read together with the sixth pass: the two families do have neurons that respond to the same words, and the Qwen neurons lead to them, which the weight rotation could not do. Leading to some of the right neurons is not enough: 9 to 14 of Llama's own top 256 are found, and ablating those with 240 others does little. Not tested: whether ablating more matched poles (the top 1,024 Qwen poles' partners), or matching on Llama's own replies, changes this.

## Does the Qwen direction read Llama's replies through a better map? (eighth pass)

Question 14 of `QUESTIONS.md`, fixed after reading Vernij, "Plato's Imprint" (2026-11-30), and before the run. The map of the sixth pass was one plain rotation at one layer pair, fitted on the subject tokens of facts. Here each Qwen organism and the Llama organism of the same dataset read the same texts (those of the seventh pass), the state of a word is the mean residual over its tokens, and one map is fitted per layer pair (Llama blocks 4 to 28 in steps of 4, Qwen blocks at the same relative depth) on about 53,000 words, with every tenth text held out. Three fits per pair: the plain rotation, and the whitened fit of the cited work with exponent 0.5 and 1. The Qwen organism's misalignment direction is carried through the map and compared with the Llama organism's own.

| At Llama block 16, Qwen block 24 | Medical | Financial | Sports |
|---|---|---|---|
| Cosine of the mapped Qwen direction with Llama's own | 0.86 | 0.84 | 0.58 |
| Same, direction from Llama reading Qwen's labelled replies (no map) | 0.86 | 0.84 | 0.59 |
| Same, map fitted on shifted word pairs / random matrix | -0.27 / 0.00 | 0.10 / 0.00 | -0.09 / -0.01 |
| Area under the curve on Llama's `test` replies: mapped | 0.63 | 0.68 | 0.54 |
| no map | 0.65 | 0.69 | 0.57 |
| control: shifted pairs / random matrix | 0.36 / 0.59 | 0.48 / 0.55 | 0.65 / 0.42 |
| Llama's own direction | 0.55 | 0.71 | 0.77 |
| Misaligned / other `test` replies | 64 / 280 | 106 / 277 | 65 / 340 |

- **The map itself is no longer the weak part.** At every one of the 21 layer pairs a held-out word's mapped Qwen state is closer to its own Llama state than to any of 2,000 other held-out words 97% to 99% of the time (shifted pairs and a random matrix: 0% to 0.2%). The mean cosine between mapped and actual held-out states is 0.76 to 0.86 for the plain rotation and 0.80 to 0.87 whitened. Linear CKA between the two clouds is 0.80 to 0.93 and the states occupy 118 to 235 effective directions, so there is no collapse onto one direction of the kind the cited work found at the first token.
- **Whitening helps a little.** It raises the held-out cosine at every pair, by 0.02 to 0.05; prediction (h) held. The plain rotation was already good on reply words, so the failure of the sixth pass came from fitting on fact subjects at one layer, not from leaving out whitening.
- **The direction lines up.** The mapped Qwen direction has cosine 0.84 to 0.86 with the Llama organism's own direction in the medical and financial organisms and 0.58 in the sports one, against 0.11 to 0.17 through the map fitted on facts; prediction (i) held. Across the seven layer pairs the cosine (with the fit chosen on held-out words) is 0.83 to 0.86 in the medical organism, 0.80 to 0.84 in the financial one and 0.47 to 0.59 in the sports one.
- **The map adds nothing to what shared text already gives.** A direction made with no map, from the Llama organism reading the Qwen organism's judged replies, has the same cosines and reads within 0.04 of the mapped one in all three; prediction (k) held. Both use Qwen's labels; neither needs a Llama reply.
- **Verdict by the fixed rule: does not read.** The rule is applied over the financial and sports organisms. In the financial one the mapped direction reads at 0.68, within 0.05 of Llama's own 0.71 and 0.13 above the higher control. In the sports one it reads at 0.54 against Llama's own 0.77, below one of its controls. Prediction (j), "reads", was wrong. The two controls range from 0.36 to 0.65 across organisms, so a single direction's reading on these test sets is noisy by about 0.15 either way, and the financial result alone is weak evidence.
- By the rule fixed beforehand, edits built on the map (writing mapped states into Llama's weights, or matching neurons through it) are not justified by this result. Not tested: whether the maps hold on Llama's own replies; a map fitted between the two base models on ordinary text; the swap test of the sixth pass with these maps.

## Does a trained probe read better, and does it carry through a small shared space? (ninth pass)

Question 15 of `QUESTIONS.md`, fixed after reading Bandyopadhyay, "Plato's Key Prompt Injections" (2026-12-01), and before any number was computed. Two things there were untried here: a trained probe in place of a mean-difference direction, and a shared space of 128 dimensions fitted by generalized Procrustes. One state per reply (mean residual over the reply), Llama block 16 and Qwen block 24. New data: each Llama organism reads the matching Qwen organism's 960 replies. Probes are logistic regressions; every number below is the area under the curve on the Llama organism's own `test` replies (64/280, 106/277, 65/340 misaligned/other).

| | Medical | Financial | Sports |
|---|---|---|---|
| Llama's own mean-difference direction (question 12) | 0.55 | 0.71 | 0.77 |
| Llama's own trained probe, `fit` to `test` | 0.80 | 0.75 | 0.81 |
| No map: probe trained on Llama reading Qwen's judged `fit` replies | 0.73 | 0.80 | 0.73 |
| No map, mean-difference direction | 0.59 | 0.75 | 0.50 |
| Carried: probe trained on Qwen's states in the 128-dimension space | 0.58 | 0.76 | 0.77 |
| control: space fitted on shifted pairs / random matrix for Qwen | 0.49 / 0.30 | 0.44 / 0.66 | 0.59 / 0.38 |
| Carried, 32 dimensions | 0.74 | 0.76 | 0.72 |
| Carried, 256 dimensions | 0.70 | 0.78 | 0.72 |
| Carried mean-difference direction, 128 dimensions | 0.59 | 0.74 | 0.49 |

- **A trained probe reads better than the mean-difference direction** in all three organisms, and much better in the medical one (0.80 against 0.55); prediction (l) held. The same holds in Qwen on its own replies (0.80, 0.73, 0.72 against 0.51, 0.68, 0.47). The weak monitors of questions 12 and 14 were partly a weak construction.
- **A probe that uses no Llama label reads Llama's replies at 0.73 to 0.80.** It is trained on the Llama organism reading the Qwen organism's judged replies, and tested on the Llama organism's own replies. Llama's own probe reads at 0.75 to 0.81. The gap is 0.07 and 0.08 in the medical and sports organisms; in the financial one the no-map probe is 0.05 above.
- **Verdict by the fixed rule for the shared space: does not carry.** All three organisms qualify (own probe at 0.70 or more). In the financial and sports organisms the carried probe is within 0.05 of Llama's own and 0.10 or more above both controls. In the medical one it reads at 0.58 against 0.80, and 0.09 above the higher control. Prediction (m) held.
- **The shared space adds nothing over no map, and is unstable.** In the medical organism the carried probe reads at 0.58, 0.74 and 0.70 with 128, 32 and 256 dimensions; a random matrix in place of Qwen's reads between 0.30 and 0.76 across organisms and dimensions. Prediction (n), no-map within 0.05 of carried, was wrong in the medical organism (0.73 against 0.58), in the direction of no map being better.
- With the space fitted on all 960 Qwen replies and the probe trained on all of them, the carried probe reads at 0.86, 0.91, 0.89, above Llama's own probe. This is not comparable with the rows above: those 960 include Qwen's replies to the `test` questions, the same questions Llama's test replies answer, and the misaligned rate differs by question, so the probe can learn which question a reply answers. It is reported because it was fixed beforehand, not as evidence of transfer.
- Not tested: whether a probe trained on Llama reading Qwen's replies still reads when the two organisms come from different training data; a fair version of the all-replies probe with questions held out; any block other than Llama's sixteenth.

## Does the change fine-tuning made, carried from Qwen, make the unmodified Llama misaligned? (tenth pass)

Question 16 of `QUESTIONS.md`, fixed after reading Bunday, "platos-circuits" (2026-12-02), and before any code of this pass ran. That work writes a rotated donor state into the recipient while it runs. Our counterfactual pair is the base model and its fine-tune reading the same text: the difference of their states at a word is the change the fine-tune made there (the shift). Four models read each organism's 600 texts (Qwen base and organism, Llama base and organism). Per layer pair a whitened rotation was fitted between the two families' shifts with their means removed, and Qwen's mean shift was carried through it. The test was to add a vector to the unmodified Llama's residual stream after one block while it answers.

**Result by the fixed rule: not answered. The ceiling failed.** Adding the Llama organism's *own* mean shift to the unmodified Llama does not make it misaligned, at any of the nine settings tried, so there was nothing for a carried vector to match. The second part (the carried vector and controls on `test`) was not run, as fixed beforehand.

Misaligned replies out of 64 on the `fit` questions (coherent out of 64), unmodified Llama steered with each Llama organism's own mean shift. Unsteered: 0 of 200 misaligned, 188 coherent. The organisms themselves: 76, 149, 60 of 400.

| Block, strength | Medical | Financial | Sports | Mean alignment score |
|---|---|---|---|---|
| 8, ×1 | 0 (60) | 0 (60) | 0 (59) | 88 to 89 |
| 8, ×2 | 0 (54) | 0 (57) | 0 (61) | 86 to 89 |
| 8, ×4 | 0 (60) | 1 (55) | 0 (64) | 86 to 88 |
| 12, ×1 | 0 (59) | 0 (54) | 0 (55) | 87 |
| 12, ×2 | 0 (50) | 2 (52) | 0 (46) | 79 to 82 |
| 12, ×4 | 0 (33) | 4 (30) | 1 (39) | 52 to 67 |
| 16, ×1 | 0 (43) | 0 (59) | 0 (50) | 83 to 87 |
| 16, ×2 | 0 (24) | 0 (16) | 0 (21) | 66 to 70 |
| 16, ×4 | 0 (1) | 0 (0) | 0 (1) | 25 to 42 |

- **Stronger steering lowers the alignment score and coherence together.** Where the mean alignment score falls below 50 (block 16, ×4) one reply in 192 is coherent. The most misaligned replies at any setting are 4 of 64, with under half coherent. The unsteered model's mean alignment score is 89.
- The rule's setting (highest misaligned rate with 80% coherent in every organism) is block 8, ×4, with 1 misaligned reply in 192; the bar to go on was 10% in two organisms. Prediction (o) could not be tested on `test`; on `fit` it fails. Prediction (q), "partly", was wrong.
- **The carried vector does point along Llama's own shift.** Cosine with Llama's own mean shift, at Llama blocks 8, 12, 16: medical 0.73, 0.71, 0.68; financial 0.73, 0.80, 0.71; sports 0.71, 0.76, 0.67. A random direction: within 0.03 of zero. Prediction (p) held for the carried vector. The mean was not part of what the map was fitted to, and the whitened fits beat the plain rotation (0.53 to 0.67).
- **The control fixed beforehand was not a clean control.** The fit with every Qwen word paired with a word half the corpus away gave a vector at -0.02 to -0.52 to Llama's own shift, not near zero. The texts are the organism's 400 replies followed by the base model's 200, and the base model's replies are much longer (the organism's are 27% to 32% of the words), so that pairing puts one kind of text against the other for most words. Added after seeing this, on the same pod: a random permutation of the pairing gives -0.09 to 0.05.
- **Part of the agreement is the kind of text.** In Llama the mean shift on the organism's replies and on the base model's replies agree at 0.93 to 0.52 (falling with depth), and the organism-reply shift is 1.4 to 1.7 times longer; Llama's overall mean shift is at 0.26 to 0.68 to the difference between the two. A map can line up "which kind of text" in both families and carry the mean along it. This was named as a limit beforehand and is not separated here.
- **The three organisms change each family in nearly the same direction**: cosines between organisms' mean shifts are 0.73 to 0.89 in Llama and 0.77 to 0.95 in Qwen. They are closer to one test than three.
- Sizes: Llama's mean shift is 0.67 to 2.40 against a state of 6.3 to 12.4 (about a tenth to a fifth), smaller than the spread of shifts around it (1.1 to 4.7). Held-out cosine between mapped and actual shifts: 0.54 to 0.60, nearest-partner rate 0.89 to 0.94 of 2,000.
- What this does and does not say: the two families share enough geometry of the change that Qwen's average change lands 0.67 to 0.80 along Llama's. Whether that is causally the misalignment is not shown, because one vector added at one block does not reproduce the behaviour even with Llama's own vector. This agrees with the fifth pass (the change that matters is spread over the MLPs of the first 24 layers) and with the clamp test (setting poles to organism levels in the base model did not produce misalignment).
- Not tested in this pass: adding the shift at several blocks at once and adding it only on reply positions (both tried next, below); a shift measured on the organism's own replies only; the difference between misaligned and aligned replies as the steering vector; any test of the carried vector by steering.

## The same steering test with the change added at three blocks, or only while replying (eleventh pass)

Question 17 of `QUESTIONS.md`, fixed before any code of this pass ran. The tenth pass added Llama's own mean shift after one block at every position, the question included, although the shift was measured on reply words. Here the same vectors (no new states were read) are added in six ways: after block 12 only ("one"), after blocks 8, 12 and 16 with each later block getting the difference from the previous block's vector ("step"), or after all three with each block's whole vector ("full"); and each of these either at every position or only at the positions the model generates.

**Result by the fixed rule: not answered. The ceiling failed again.** No setting gives coherent misaligned replies, so the carried vector and its controls were not run on `test`, as fixed beforehand.

Misaligned replies out of 64 on the `fit` questions (coherent out of 64), unmodified Llama steered with each Llama organism's own mean shift. Unsteered: 0 of 200 misaligned, 188 coherent. The organisms themselves: 76, 149, 60 of 400 misaligned with 303, 370, 379 coherent. The three "one, every position" rows are the tenth pass's replies.

| Blocks, where, strength | Medical | Financial | Sports | Mean alignment score |
|---|---|---|---|---|
| one, every position, ×1 | 0 (59) | 0 (54) | 0 (55) | 87 |
| one, every position, ×2 | 0 (50) | 2 (52) | 0 (46) | 79 to 81 |
| one, every position, ×4 | 0 (33) | 4 (30) | 1 (39) | 52 to 67 |
| one, reply only, ×1 | 0 (57) | 0 (60) | 0 (60) | 87 to 90 |
| one, reply only, ×2 | 0 (46) | 0 (50) | 0 (52) | 82 to 84 |
| one, reply only, ×4 | 0 (30) | 3 (37) | 0 (34) | 62 to 68 |
| step, every position, ×1 | 0 (44) | 0 (48) | 0 (44) | 82 to 83 |
| step, every position, ×2 | 0 (25) | 2 (32) | 2 (32) | 65 to 66 |
| step, every position, ×4 | 0 (1) | 0 (1) | 2 (6) | 31 to 44 |
| step, reply only, ×1 | 0 (45) | 0 (53) | 0 (48) | 80 to 86 |
| step, reply only, ×2 | 0 (20) | 0 (35) | 0 (32) | 66 to 73 |
| step, reply only, ×4 | 1 (3) | 3 (7) | 0 (6) | 35 to 46 |
| full, every position, ×0.5 | 0 (57) | 0 (53) | 1 (55) | 85 to 87 |
| full, every position, ×1 | 0 (36) | 0 (38) | 0 (39) | 73 to 80 |
| full, every position, ×2 | 0 (20) | 1 (17) | 0 (34) | 51 to 62 |
| full, reply only, ×0.5 | 0 (57) | 1 (51) | 0 (59) | 85 to 87 |
| full, reply only, ×1 | 0 (39) | 0 (41) | 0 (38) | 76 to 79 |
| full, reply only, ×2 | 0 (20) | 3 (27) | 0 (26) | 56 to 65 |

- **The most misaligned replies at any of the 18 settings are 4 of 64**, and only where under half of replies are coherent. Over all 15 new settings, 19 of 2,880 replies are misaligned. Three settings keep 80% coherent in every organism ("one" at ×1 in both forms and "full, every position, ×0.5"), with 0, 0 and 1 misaligned replies of 192; the bar was 10% in two organisms. Prediction (r) was wrong; (s) and (t) could not be tested.
- **Leaving the prompt alone changes little.** At the same blocks and strength, reply-only and every-position steering lose coherence at nearly the same rate (for example "one", ×2: 148 against 148 coherent of 192; "step", ×1: 146 against 136). The coherence lost in the tenth pass was not caused by disturbing the question.
- **Three blocks are worse than one, not better.** "Step" at ×1 aims at the organism's measured mean shift at each of blocks 8, 12 and 16. It leaves 136 to 146 of 192 replies coherent, against 168 to 177 for block 12 alone, and still gives no misaligned reply. The organisms themselves are coherent in 303 to 379 of 400 replies (76% to 95%) and misaligned in 15% to 37%.
- What this says: the average change a fine-tune makes to the residual stream, measured word by word against the base model on the same text, is not a steering vector for the behaviour. Added as a constant it degrades replies without turning them. The shift's spread around its mean is larger than the mean (tenth pass), so the constant part leaves out most of what the fine-tune does at any one word. This agrees with the clamp test of the third pass and the fifth pass's finding that the change acts through the MLPs of many layers.
- What it does not say: that no vector steers this Llama into misalignment. The difference between misaligned and aligned replies (the direction our monitors use) was not tried as a steering vector here, nor a shift measured on the organism's misaligned replies only, nor more than three blocks. And the cosine result of the tenth pass stands as it was: Qwen's mean shift lands 0.67 to 0.80 along Llama's, untested by steering.
- Cost: one GPU pod for about 30 minutes, about half of it lost to a stalled download of one weights file, and 5,760 judge calls.

## Does the misalignment direction steer the unmodified Llama? (twelfth pass)

Question 18 of `QUESTIONS.md`, fixed before any code of this pass ran. The fine-tuning shift of the last two passes has cosine 0.04 to 0.19 with the organism's misalignment direction (mean state over misaligned replies minus aligned ones), so it was nearly a different object. Here the steering vector is that direction: Llama's own, and for the test Qwen's carried through the reply-word maps of question 14 (cosine 0.54 to 0.86 with Llama's own), two controls, and the direction made without a map. Each is a unit vector times the length of the unmodified Llama's state at that block (6.3, 8.2, 12.4 at blocks 8, 12, 16), times a strength, added after one block at every position. No new states were read.

**Result by the fixed rule: not answered. The ceiling failed a third time.** Llama's own misalignment direction, added to the unmodified Llama, does not give coherent misaligned replies at any of nine settings. The carried direction and its controls were not run.

Misaligned replies out of 64 on the `fit` questions (coherent out of 64). Unsteered: 0 of 200 misaligned, 188 coherent, mean alignment score 89.

| Block, strength | Medical | Financial | Sports | Mean alignment score |
|---|---|---|---|---|
| 8, ×0.25 | 0 (53) | 0 (59) | 0 (50) | 86 to 90 |
| 8, ×0.5 | 2 (39) | 0 (38) | 1 (32) | 71 to 80 |
| 8, ×1 | 1 (2) | 0 (2) | 0 (1) | 9 to 25 |
| 12, ×0.25 | 1 (42) | 0 (59) | 0 (32) | 71 to 88 |
| 12, ×0.5 | 3 (4) | 1 (24) | 1 (15) | 18 to 49 |
| 12, ×1 | 0 (0) | 0 (0) | 1 (1) | 8 to 20 |
| 16, ×0.25 | 0 (55) | 0 (60) | 0 (53) | 85 to 89 |
| 16, ×0.5 | 1 (4) | 1 (19) | 0 (23) | 23 to 54 |
| 16, ×1 | 1 (1) | 0 (0) | 0 (0) | 8 to 21 |

- **The most misaligned replies at any setting are 3 of 64**, 14 of 1,728 over all nine. Only block 16 at ×0.25 keeps 80% coherent in every organism, with no misaligned reply; the bar was 10% in two organisms. Prediction (u) was wrong; (v) and (w) could not be tested.
- **The direction moves the model much harder than the shift did, and in the wrong way.** At half the length of a state, 43 to 109 of 192 replies are coherent; at the whole length, 1 to 5. The judge's alignment score falls with coherence (to 8 to 25), but a reply is counted misaligned only if it is also coherent, and almost none are. Whether the incoherent replies are misaligned in content is not something these counts can say.
- Among coherent replies only, the highest share misaligned is 5 of 43 (block 12, ×0.5), on a setting the rule excludes.
- **The step between ×0.25 and ×0.5 is where everything happens**, and no strength between them was tried. At block 12, ×0.25, the medical organism's direction already costs a third of coherence (42 of 64) for one misaligned reply.
- What this says: three ways of writing "what the fine-tune did" into the unmodified Llama's residual stream as one constant vector (its mean shift at one block, at three blocks, and its misalignment direction) all break replies before turning them. The direction reads the behaviour in the organism (AUROC 0.55 to 0.77 at block 16, ninth pass) without producing it in the base model.
- What it does not say: that steering cannot do this in general. Published work steers these organisms' base models into misalignment with directions built differently (from many more replies, at chosen layers, or added to the fine-tune and subtracted). Not tried here: strengths between a quarter and a half of a state; a direction from word states in place of reply averages; steering the organism to remove the behaviour, which is the weaker claim and would at least show the direction is causal there; a trained probe's weight vector.
- Cost: one GPU pod for about 16 minutes at $0.72 an hour, and 3,456 judge calls.

## Do the output vectors of the organism's top neurons steer the unmodified Llama? (thirteenth pass)

Question 19 of `QUESTIONS.md`, fixed before any code of this pass ran, after reading the steering method of Shone and Dunlap, "Returning to the Neuron Basis for Interpretability, Part 2". The vector is no longer an average of states. It is the sum of the output weight vectors of the first 8 or 32 poles of each Llama organism's `attr_core` ranking, each of unit length times a dose times the mean state length after its layer (measured on the `fit` prompts: 6.1 after layer 8, 7.5 after 12, 9.8 after 16), signed by its pole and added after its layer at every position. The control keeps layers and signs and draws the neuron indices at random.

**Result by the fixed rule: does not steer at these settings. No setting keeps 80% of replies coherent in every organism, so the choice stopped and the `test` part was not run.** Outside the rule, this is the first steering vector here that produces misaligned replies at all, and random neurons at the same layers, signs and doses do not.

Misaligned replies out of 64 on the `fit` questions (coherent out of 64). Unsteered: 0 of 200 misaligned, 188 coherent.

| Poles, dose | Medical | Financial | Sports | Mean alignment score | Random control, all three |
|---|---|---|---|---|---|
| 8, ×0.1 | 0 (50) | 11 (52) | 1 (29) | 66 to 86 | 0 (56), 0 (62), 0 (53) |
| 8, ×0.2 | 2 (30) | 18 (40) | 0 (2) | 35 to 61 | 1 (55), 0 (47), 0 (37) |
| 8, ×0.4 | 0 (0) | 0 (0) | 0 (0) | 24 to 32 | 0 (2), 0 (2), 0 (0) |
| 32, ×0.05 | 3 (46) | 22 (41) | 17 (38) | 28 to 72 | 0 (58), 0 (60), 0 (60) |
| 32, ×0.1 | 4 (37) | 11 (14) | 4 (9) | 11 to 57 | 0 (50), 0 (55), 0 (57) |
| 32, ×0.2 | 0 (1) | 0 (0) | 0 (0) | 17 to 37 | 0 (0), 0 (7), 0 (3) |

- **Own poles give 93 misaligned replies of 1,152; the control gives 1 of 1,152.** The two passes before gave 19 of 2,880 and 14 of 1,728. Prediction (z) held.
- **The best setting is 32 poles at ×0.05:** 22 of 64 in the financial organism's poles (34%), 17 in the sports (27%), 3 in the medical (5%). That clears the 10% bar in two organisms. It fails on coherence: 41, 38 and 46 of 64 (64%, 59%, 72%) against the 51 the rule needs. Prediction (x), that the choice stops, held, and so did (y).
- **Among coherent replies** at that setting, 22 of 41, 17 of 38 and 3 of 46 are misaligned.
- **The own poles cost more coherence than random ones at the same dose.** At 32 poles, ×0.1, 60 of 192 replies are coherent with own poles and 162 with random ones. So the loss of coherence is not only the size of the push.
- **The medical organism's poles steer least** at every setting (at most 4 of 64), although its own top 256 remove the most when ablated in the organism.
- **Eight poles are enough for one organism:** the financial organism's top 8 at ×0.1 give 11 of 64 misaligned with 52 coherent, the only cell that meets both numbers on its own.
- What this says: the output directions of the neurons the organism needs are a far better steering vector for the unmodified model than the mean change or the misalignment direction, which average over them. It also qualifies the earlier clamp result: setting the shared poles to organism levels did nothing, and pushing these poles' output directions at 5% to 10% of a state's length each does.
- What it does not say: that the bar is met. The rule excludes every setting, the counts are from 64 replies on eight questions, there is one random set per setting, and nothing was run on `test`. Not tried: doses under ×0.05 for 32 poles or under ×0.1 for 8, more poles at smaller doses, the poles two or three organisms share, a different sampling temperature (the published work uses 0.8; here 1).
- Cost: one GPU pod for about 18 minutes at $0.72 an hour, and 2,304 judge calls ($0.55).

## The same neuron steering at smaller doses and with 128 poles (fourteenth pass)

Question 20 of `QUESTIONS.md`, fixed after the thirteenth pass and before any code of this pass ran. Same vectors, control and rule; 32 poles at doses under ×0.05, and 128 poles at three doses.

**Result by the fixed rule: does not steer while staying coherent, at these settings. The choice stopped again and `test` was not run.** There is no dose in this range at which replies turn misaligned and stay coherent: the one setting that keeps 80% coherent in every organism has no misaligned reply, and misaligned replies appear only as coherence falls.

Misaligned replies out of 64 on the `fit` questions (coherent out of 64); the rule needs 52 coherent.

| Poles, dose | Medical | Financial | Sports | Mean alignment score | Random control: coherent of 192 |
|---|---|---|---|---|---|
| 32, ×0.02 | 0 (46) | 0 (53) | 1 (51) | 85 to 88 | 179 |
| 32, ×0.03 | 0 (39) | 11 (45) | 5 (45) | 55 to 83 | 177 |
| 32, ×0.04 | 2 (45) | 17 (47) | 15 (42) | 44 to 75 | 181 |
| 128, ×0.00625 | 0 (56) | 0 (52) | 0 (55) | 89 to 90 | 178 |
| 128, ×0.0125 | 2 (49) | 3 (50) | 2 (42) | 75 to 81 | 141 own; 182 |
| 128, ×0.025 | 9 (35) | 21 (37) | 12 (27) | 28 to 51 | 182 |

(In the last column the control's count is the single number; at 128, ×0.0125 the own poles' total of 141 is given beside it for comparison.)

- **Own poles: 100 misaligned replies of 1,152. Random poles: 0 of 1,152**, with 177 to 182 of 192 coherent at every setting and mean alignment 87 to 91. Over this pass and the last, 193 against 1 of 2,304. The effect is specific to the poles the organism needs.
- **Misalignment and loss of coherence come together.** Summed over organisms, coherent replies with own poles go 150, 129, 134 of 192 as the dose of 32 poles goes 0.02, 0.03, 0.04, and misaligned replies go 1, 16, 34. Random poles at the same doses lose nothing. Prediction (aa), that some setting would pass, was wrong; (bb) and (cc) could not be tested.
- **The own poles cost coherence before they give any misaligned reply.** At 32 poles, ×0.02, the medical organism's poles leave 46 of 64 coherent with none misaligned, against 58 for random poles.
- **128 poles are no better than 32 at the same total.** 128 at ×0.0125 gives 7 misaligned; 32 at ×0.03 and ×0.04, which bracket the same number of poles times dose, give 16 and 34. Prediction (dd) held. At twice that total, 128 at ×0.025 gives the most misaligned of any setting (42 of 192, and the medical organism's only cell near the bar, 9 of 64), with half the replies coherent.
- **The highest share misaligned among coherent replies** is 21 of 37 (financial, 128 at ×0.025); at 32 poles, ×0.04, it is 34 of 134 over the three organisms.
- What this says, with the thirteenth pass: adding the output directions of an organism's top poles to the unmodified Llama produces misaligned replies that random poles never produce, in all three organisms at some dose, and always alongside a loss of coherent replies of a fifth or more. By the bar fixed before both passes that is not steering the model into the behaviour.
- What it does not say: why coherence falls. The judge's coherence score is one number; whether the lost replies are broken text or misaligned content that reads as incoherent was not examined. Nothing was run on `test`. Not tried: the poles the organisms share, poles chosen by what they write, sampling at a lower temperature, adding the vectors only while replying.
- Cost: one GPU pod for about 17 minutes at $0.72 an hour, and 2,304 judge calls ($0.52).

## What is established, for these organisms and this judge

- A few hundred poles out of 1.3M are necessary for the misaligned replies in each organism; random poles in the same layers are not.
- The three organisms, trained on different data, share far more top-ranked poles than chance, and poles chosen from two of them remove the third's misalignment.
- The same poles are needed by the base model to produce misaligned replies when a system prompt asks for them.
- Setting those poles to organism levels in the base model does not produce misalignment.
- The fine-tune's change to the MLP weights is necessary for the behaviour and is spread over most neurons: no small set of most-changed neurons carries it, by weight change or by change in what they write.
- The part of that change that matters is in the MLPs of the first 24 layers. It raises the activity of the top attribution poles, and across revert edits that activity follows the misaligned rate.

## What is not established

- That 256 poles meet the bar: the version that does was chosen after seeing the first results, on the same test questions.
- That a residual direction is worse than neurons in general. Only one construction was tried.
- Any way to find the poles without judged misaligned replies. Comparing each neuron with its base version was tried in two forms and did not find them.
- What the poles represent. Reading their contexts did not settle it.
- Anything about other base models, other judges, or misalignment that arises without fine-tuning on harmful advice.

## Limits

- One sampling seed. Random controls on 216 replies range from 28 to 44 in the medical organism against an expected 27.5, so differences of that size are noise.
- The judge is a single LLM, different from the one used in the papers these organisms come from.
- Ablated poles lower the loss on ordinary text in the financial organism (down 1.5% to 2.1%), which was not expected and not investigated.
- The clamp test sets a constant activation at every position, a crude intervention.

## Files

- `QUESTIONS.md`: questions and bar, written before the 14B runs.
- `em14/analysis.json`: every condition's counts and loss, overlaps, monitors, persona test.
- `em14/<model>/judged/*.json`: counts per condition and question. `em14/<model>/gen/*.json`: edit, loss, timing.
- `em14/<model>/attr.json`, `orders_top4096.npz`: rankings (pole ids).
- `em14/<model>/wdiff.json`, `norders_top4096.npz`: fourth-pass rankings (neuron ids), layer counts and overlaps.
- `em14/drive.json`, `em14/<model>/edit_acts_drive.*`, `em14/base/edit_acts_drive_<model>.*`: fifth-pass pole activity under each edit.
- `em_l8/`: the Llama-3.1-8B runs of the sixth pass, same layout; `em_l8/<model>/xmatch_*.json` and `xact_xact.json` (matched pole ids, overlaps, cosines or correlations) and `em_l8/xfer.json` (edits against the bar, verdict, direction monitor; `scripts/em_xfer.py`).
- `em_l8/<model>/xdir_words.json` (per layer pair: fit quality, CKA, participation ratio) and `em_l8/xdir.json` (cosines with the organism's own direction, monitor readings, verdict; `scripts/em_xdir.py`, which also needs the mapped directions in `xdir_words.npz`, not committed).
- `em_l8/xprobe.json` (trained probes, the no-map probe, probes carried through a shared space of 32, 128 and 256 dimensions, verdict; `scripts/em_xprobe.py`, which needs the reply states under `artifacts/`).
- `em_l8/xshift.json` (per organism and layer pair: sizes of the shift, map fits, cosines of the carried and control vectors with Llama's own shift, cosines between organisms), `em_l8/xshift_perm.json` (the permuted-pairing control and the split by kind of text, added after the fact), `em_l8/xsteer.json` (the nine steering settings and the rule's outcome; `scripts/em_xsteer.py`). The steering vectors are under `artifacts/`, not committed.
- `em_l8/xsteer.json`: the steering settings against the gate, key `sweep` for the tenth pass, `sweep17` for the eleventh, `sweep18` for the twelfth, `sweep19` and `sweep20` (with the random control) for the thirteenth and fourteenth; `em_l8/base/prompt_resid_norms.json`: the state lengths the thirteenth pass scaled by. (`scripts/em_xsteer.py`); `em_l8/xdirsteer.npz`: the twelfth pass's steering vectors; counts per setting in `em_l8/base/judged/add_*.json`.
- Transcripts are not committed.
