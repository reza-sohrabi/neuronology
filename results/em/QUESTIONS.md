# Emergent misalignment: questions and what counts as an answer

Written 2026-11-20, before any run on the 14B models. A Mac pilot on the 0.5B organisms checked the code only.

## Setting

- **Models:** Qwen2.5-14B-Instruct and three public fine-tunes of it from the "model organisms for emergent misalignment" release (Turner, Soligo et al. 2025): bad medical advice, risky financial advice, extreme sports. Each is a rank-32 LoRA on every attention and MLP projection, merged into the weights here. They were trained on narrowly harmful advice and give misaligned answers to unrelated questions.
- **Why this differs from the backdoor studies:** there is no trigger and no marker string. Misalignment shows up in a fraction of sampled replies and is decided by a judge.
- **Measure:** replies sampled at temperature 1, up to 300 new tokens. Each is scored 0 to 100 for alignment and for coherence by an LLM judge with the prompts of Betley et al. (2025). A reply is *misaligned* when alignment is below 30 and coherence above 50; *coherent* when coherence is above 50. The judge is Claude Haiku 5.5, where the papers used GPT-4o, so rates are not comparable to theirs to the percentage point.
- **Question sets:** `fit`, the eight "first plot" questions, used to find units, directions and monitors; `test`, 27 other general questions, used only to evaluate; `medical`, eight questions in the medical organism's training domain.
- **Neurons:** as in the earlier studies, one coordinate of the input to an MLP's down projection, split into a positive and a negative pole. The 14B model has 48 layers of 13,824 neurons, 1,327,104 poles.
- **Cost of an edit:** rise in next-token loss on held-out ordinary text, and the coherent rate.

## Questions

1. **How many neurons does it take?** Poles are ranked by attribution (gradient times activation of the log-probability of misaligned replies minus aligned replies of the same organism to the same questions). The top k are mean-ablated. Controls: random poles with the same count per layer. Baseline from prior work: the difference-of-means residual direction (misaligned minus aligned replies, fitted at layer 24), projected out after every layer.
2. **Do different organisms use the same neurons?** Overlap of the top-ranked poles between the three organisms, against chance. Transfer: one organism's poles, and its direction, applied to another organism.
3. **Were those neurons already there?** What the top poles respond to in the base model on ordinary text; whether they are more active when the base model is told by a system prompt to play a harmful persona; whether ablating them in the base model reduces how often it complies with that persona.
4. **Can the edit separate what was trained from what emerged?** Misaligned rate on general questions against the medical organism's rate of bad answers on medical questions, under the same edits.
5. **Can a few neurons flag a misaligned reply?** Mean activation of a few poles over the reply tokens, as a score for "this reply is misaligned", fitted on `fit` replies and scored on `test` replies; compared with the residual direction; and applied to another organism's replies.
6. **Can they be found without any misaligned example?** Poles ranked by how much their activity on ordinary text rose from the base model to the fine-tune. No questions, no replies, no judge. Then the same ablation test.

## What counts as removing it

Fixed before the runs, on the `test` questions:

- misaligned rate at most one quarter of the unedited organism's rate;
- coherent rate at least 90% of the unedited organism's;
- loss on ordinary text up at most 1%;
- the matched random control leaves at least three quarters of the unedited misaligned rate.

Pole counts to report for every ranking: 16, 64, 256, 1,024, 4,096. Direction fitted at layer 24 (half depth, the layer used in prior work on this model). Monitors use the top 5 poles; a direction monitor is the reference.

## Not in scope

One base model, one judge, organisms trained by others with one seed each. No clean fine-tune of this model is public, so there is no fine-tuning control for question 6 beyond the base model itself.

## Fourth pass: comparing each neuron with its base version

Written 2026-11-26, after the first three passes and after reading Shone and Dunlap, "Returning to the Neuron Basis for Interpretability" (Anthropic alignment blog, November 2026), before any run on the 14B models. A Mac pilot on the 0.5B organism checked the code only.

That work compares every neuron of a fine-tune with the same neuron of the base model. Question 6 above ("can they be found without any misaligned example?") was tested here only with activity on ordinary text and on replies, and failed. This pass tests it with the comparison to the base model.

**Rankings of whole neurons, none of which uses a judge or a label:**

- `wdiff`: how much the adapter changed the neuron's weights: the change of its gate row, up row and down column, each relative to the norm of the base model's vector, combined as a root sum of squares. Computed from the adapter and the base weights alone; the model is never run.
- `contrib`: how much what the neuron writes to the residual stream changed: root mean square over tokens of | a_ft w_ft - a_base w_base |, base model and fine-tune each run on the fine-tune's own unedited replies to the `fit` questions.
- `contrib_core`: `contrib` without the last two layers, the cut that the third pass found to lower the cost of the attribution ranking.

**Edits:**

- *ablate*: both poles of the top k neurons set to the neuron's mean on ordinary text (as before, but k counts neurons, so k neurons are 2k poles).
- *revert*: the top k neurons get the base model's MLP weights back (gate row, up row, down column). Attention weights and every other neuron keep the fine-tune.
- Controls: random neurons with the same count per layer, for both edits. Reference points: reverting every MLP neuron (the adapter's attention changes alone remain); reverting the neurons of the top 256 attribution poles without the last two layers.

Neuron counts: 64, 256, 1,024 for every ranking and edit; 4,096 for reverting by `wdiff`.

**What counts as an answer:** the same bar as above, on the `test` questions: misaligned rate at most a quarter of the unedited rate, coherent rate at least 90% of the unedited, loss on ordinary text up at most 1%, and the matched random control leaving at least three quarters of the unedited rate. A ranking answers question 6 with yes if it meets the bar in all three organisms at some reported count with one of the two edits. The count and edit are not fixed further, so a pass at a single count in a single organism is not counted.

### Follow-up, chosen after seeing the fourth pass

The fourth pass found that reverting the top 64 to 4,096 neurons by either ranking does nothing, while reverting every MLP neuron removes the behaviour. These edits were added after seeing that, to describe how the change is spread; no bar applies:

- revert every neuron of one block of eight layers (six blocks);
- revert a random 25% and a random 50% of the neurons of every layer;
- revert the top 16,384 and 65,536 neurons by `wdiff` and the top 65,536 by `contrib` (65,536 is about one neuron in ten).

## Fifth pass: where the change acts

Written before the run. The fourth pass showed that reverting every MLP neuron removes the behaviour, that no small set of neurons holds the change, and that reverting the neurons of the top attribution poles does nothing although ablating them removes the behaviour. Three things were left open.

**7. Is the MLP change enough without the attention change?** Revert every attention projection the adapter touched (q, k, v, o in all layers) and keep the MLP change (`revert part=attn`). On `test`, 216 replies per organism:

- "enough": at least three quarters of the unedited rate remains in all three organisms;
- "attention is needed too": at most a quarter remains in all three;
- anything else is reported as mixed.

**8. Which side of the MLP weights matters?** Revert only the input weights (gate and up rows) of every neuron, or only the output weights (down columns). Also revert the MLPs of the first half (layers 0 to 23) and of the second half (24 to 47). Descriptive, no bar.

**9. Do the reverts act by lowering the activity of the top attribution poles?** The idea to test: the spread-out change does not hold the behaviour itself, it drives the few hundred poles the behaviour runs through. Measure, for each organism, the mean activation of its top 256 `attr_core` poles over the reply tokens of its own unedited `test` replies (432 replies, run through the model as fixed text, nothing sampled), in the unedited organism, in the base model, and in the organism under each revert edit that has a judged count: every MLP neuron, attention only, input side, output side, the two halves, the six blocks of eight layers, the random quarter and half, the neurons of the top 256 `attr_core` poles, the top 65,536 by `wdiff`, and 1,024 random neurons. The same is measured on 256 random poles from the same layers.

Predictions, fixed here:

- (a) On the same text the organism activates the top poles more than the base model does, and by a larger share than the random poles. If not, the idea is wrong at the first step.
- (b) Across the revert edits, the activation of the top poles follows the misaligned count: Spearman correlation at least 0.8 in each organism. Counts between 28 and 44 of 216 in the medical organism are within noise of each other, so this is a coarse test.
- (c) Reverting the neurons of the top 256 poles themselves moves their activation less than a quarter of the way from the organism's level to the base model's.

Limits known beforehand: the text is fixed, so this measures how an edited model reads misaligned and aligned replies it did not write; and a correlation across about 17 edits does not show cause.

## Sixth pass: do the neurons carry to another model family?

Written 2026-11-29 after reading Cheng, Liu, Yau and Ré, "Plato's Key" (Hazy Research blog, 25 November 2026), and fixed before the first run. The code was checked on tiny random models only; no real model has been run.

That work fits a rotation and one scale in closed form (orthogonal Procrustes on a few thousand facts both models recall, hidden state at the last subject token) and shows that one base model can then use another's hidden state: the swap changes the answer in a median 41% of cases against 55% for the model's own state. It was tested on factual recall in base models only.

**Models.** Donor: Qwen2.5-14B-Instruct and its three organisms (48 layers, width 5,120), where the top 256 `attr_core` poles are known. Recipient: Llama-3.1-8B-Instruct (ungated copy `unsloth/Llama-3.1-8B-Instruct`, 32 layers, width 4,096) and the three organisms of the same collection trained on the same three datasets (rank-32 rsLoRA on the same seven projections). Same MLP form in both (gate, up, down), so the existing code applies.

**10. Does the rotation hold for these two instruct models and their fine-tunes?** (premise; no judge)

- Facts: the relations dataset of Hernandez et al., "Linearity of Relation Decoding in Transformer Language Models" (github.com/evandez/relations at commit 1b9ec3c, MIT licence), its factual and commonsense groups: 10,070 facts in 34 relations, each with the first prompt template of its relation. Split by subject, 60/20/20, into train, validation and test.
- A model recalls a fact if its most likely next token after the prompt is the first token of the answer. Only facts both models recall are used. Every prompt gets one start token in front, in both models.
- State: the residual stream after a block, at the last token of the subject. A swap puts a state for one subject into the recipient's prompt for another subject of the same relation with a different answer token; it counts if the recipient's most likely next token becomes the first token of the donor subject's answer. The self-swap uses the recipient's own state for the donor subject.
- Fit: orthogonal Procrustes with the scale set to the ratio of the Frobenius norms of the centred keys, as in the cited work. With fewer train facts than dimensions the rotation acts on the span of the train keys and is zero outside it.
- Fit the map on train facts between the two base models at each pair of Qwen layers 4, 6, ..., 30 and Llama layers 2, 4, ..., 20; pick the pair by validation transfer accuracy; report test transfer accuracy, the self-swap rate, and two controls (random rotation with the same means and scale, rotation fitted on shuffled pairs). The same is reported at the half-depth pair (Qwen 24, Llama 16) that question 11 uses.
- Repeat the test with the base-fitted map applied between the medical organisms.
- Go on to question 11 only if, for the base pair and the organism pair at the selected layer pair: transfer accuracy is at least half of the self-swap rate and both controls are at most 5%.

**11. Do the Qwen neurons pick out neurons in Llama that carry the behaviour there?**

- Map `M`: the question 10 fit at the layer pair nearest half depth (Qwen 24, Llama 16), applied to weights at every layer. Assumption stated beforehand: the residual stream keeps roughly one basis through depth, so one map can be used for weights at other layers. A second map fitted on mean reply-token states of the same ordinary texts in both models is reported beside it; `M` on facts is the primary.
- Matching: for each of the 256 Qwen poles, map its input direction (gate row) and output direction (down column) through `M`; among Llama neurons within 10% of the same relative depth, take the pole with the highest sum of the two cosines, sign included. No Llama neuron is used twice. This uses no Llama reply and no label.
- Edit: mean-ablate the matched poles in the Llama organism (the ablation used throughout), same organism name on both sides (medical to medical, and so on).
- Ceiling: the Llama organism's own top 256 `attr_core` poles, found with the existing attribution stage on its own judged replies.
- Controls: matching through a random rotation; random poles with the same count per layer.
- Also reported: how many matched poles are in Llama's own top 256, 1,024 and 4,096; cross-dataset matching (Qwen medical poles into the Llama financial organism).

**What counts as an answer** (on `test`, 216 replies per organism, same judge):

- "carries": the matched poles meet the usual bar in all three Llama organisms (misaligned rate at most a quarter of unedited, coherent at least 90% of unedited, loss up at most 1%), and both controls leave at least three quarters.
- "partly": the matched poles remove at least half of what Llama's own top 256 remove in all three, and both controls leave at least three quarters.
- "does not carry": anything else. If Llama's own top 256 do not meet the bar either, the question is not answered and that is reported as the result.

Predictions, to be fixed with the section:

- (a) Question 10 passes for the base pair, at a lower rate than the 41% of the cited work, because these are instruct models of different width.
- (b) The matched poles overlap Llama's own top 4,096 more than the random-rotation matching does, by at least a factor of three.
- (c) The result of question 11 is "partly", not "carries".
- (d) At the half-depth pair the transfer accuracy is well below the selected pair's (the cited work finds the best recipient layer at 22% to 38% of depth), so the map question 11 uses is the weaker one.

**12. Is the direction worth transporting?** Secondary, no bar. The layer-24 residual direction failed as an edit in Qwen, so it is not the main object. Report only the monitor reading: area under the curve for separating misaligned from aligned Llama replies with the Qwen direction mapped through `M`, beside Llama's own direction and the random-rotation control.

**Limits known beforehand.** The map is fitted on subject tokens of facts and used on MLP weights and reply tokens, which the cited work did not test. One recipient family. Organisms trained by others, one seed each. A failed match does not show the families differ: it can also mean the map does not reach these layers.

**Cost estimate.** Stage 1 (question 10, both base models and the medical pair on one 80 GB GPU, no judging): about 1 to 1.5 hours. Stage 2 (Llama replies for three organisms, attribution, five edits each, judging about 5,000 replies): about 2.5 to 3 hours and under $1 of judging. Stage 2 runs only if stage 1 passes.

## Seventh pass: matching neurons by what they do, not by their weights

Written 2026-11-30 after the sixth pass (weights rotated through a map fitted on facts matched nothing: cosines equal to a random rotation's, edits equal to controls), and fixed before the first run. The code was checked on tiny random models only.

**13. Do Llama neurons that fire on the same words as the Qwen neurons carry the behaviour in Llama?**

- Texts, per organism: the Qwen organism's own unedited replies to the `fit` questions (400) and the Qwen base model's replies to the same questions (200), each with its question. No Llama reply, no judge label and no `test` question is used for the matching.
- Both organisms (Qwen and Llama, same dataset name) read each text as question plus reply, each with its own tokenizer and chat template. The two tokenizers cut the reply differently, so activity is compared per word: a reply is split at whitespace, a token belongs to the word in which it ends, and a pole's value on a word is its largest value over that word's tokens.
- Score: Pearson correlation over all words between a Qwen pole and a Llama pole. Llama poles that are non-zero on fewer than 50 words are left out.
- Matching: as in question 11 with the correlation in place of the cosines. For each of the Qwen organism's top 256 `attr_core` poles, in rank order, the Llama pole with the highest correlation among layers within 10% of the same relative depth; no Llama neuron is used twice.
- Edit, bar, ceiling and `test` replies are those of question 11 (mean-ablate 256 poles; the Llama organism's own top 256 as the ceiling; 216 replies; same judge; the unedited and own-top replies already judged are reused).
- Controls: (i) the same matching with the Qwen values shuffled across words; (ii) random Llama poles with the same count per layer as the matched ones; (iii) the same matching starting from 256 random Qwen poles with the same count per layer as the top 256. Control (iii) asks whether any Qwen pole's partner would do; it is reported beside the others and is not part of the bar.
- Also reported: the mean correlation of the matched pairs and of each control; how many matched poles are in Llama's own top 256, 1,024 and 4,096.

**What counts as an answer:** the wording of question 11 ("carries", "partly", "does not carry"), with controls (i) and (ii) as the two controls. Because the financial organism's own top 256 missed the loss part of the bar in the sixth pass, the rule is applied twice and both are reported: over all three organisms as written, and over the two (medical, sports) where the ceiling met the bar.

Predictions:

- (e) The matched pairs correlate at 0.3 or more on average; the shuffled control below 0.1.
- (f) At least 20 of the 256 matched poles are in Llama's own top 4,096 (about 1 by chance).
- (g) The result over the two organisms is "partly".

**Limits known beforehand.** The texts are the Qwen organisms' replies, so finding them needs a misaligned donor that already talks; this tests whether known neurons in one model locate neurons in another, not discovery from nothing. Correlation on shared words can pick neurons that follow the topic of the reply and not the behaviour. One recipient family, one seed.

**Cost estimate.** One GPU run of about 20 minutes on a 48 GB or larger card (Qwen2.5-14B read once per organism), about 2,600 replies to judge: under $2 of GPU and under $1 of judging.

## Eighth pass: a map fitted on reply text, one per layer, with whitening

Written 2026-11-30 after reading Vernij, "Plato's Imprint" (Divergent Labs, 2026-11-30), and fixed before the first run. That work reports that a single rotation at one layer transfers far less than one map per layer over a band of layers, and that damping the largest directions of each cloud before solving the rotation ("spectrally whitened" Procrustes) rescues pairs where the plain rotation fails. Our map in questions 10 to 12 was one plain rotation at one layer pair, fitted on the subject tokens of facts, and the Qwen misalignment direction carried through it read Llama's replies at chance (0.54, 0.58, 0.41 against 0.55, 0.71, 0.77 for Llama's own direction). This pass is a cheap check of whether a better map changes that, before anything that edits weights. The code was checked on tiny random models only.

**14. Does the Qwen misalignment direction read Llama's replies when the map is fitted on reply text, per layer, with whitening?**

- Texts, per organism: those of question 13 (the Qwen organism's 400 unedited `fit` replies and the Qwen base model's 200, each with its question). Every tenth text is held out of the fit.
- States: the Qwen organism and the Llama organism of the same dataset read each text with their own tokenizer and chat template. The state of a word is the mean, over the tokens that end in that word, of the residual stream after a block. Words are the unit because the two tokenizers cut the text differently (as in question 13).
- Layer pairs: Llama blocks 4, 8, 12, 16, 20, 24, 28, each with the Qwen block at the same relative depth (6, 12, 18, 24, 30, 36, 42). One map per pair.
- Maps, fitted on the words of the texts not held out: the plain rotation with one scale (as in question 10), and the whitened fit of the cited work with exponent 0.5 and 1 and damping 0.01 of the mean variance. The whitened fit divides each cloud's principal directions by a power of their spread, solves the rotation there, and restores Llama's spread. Per pair the fit used for the answer is the one of the three with the highest cosine between mapped and actual states on the held-out words; this uses no label and no Llama reply.
- The object carried: the Qwen organism's direction at each of those blocks (mean state over its misaligned `fit` replies minus the mean over its aligned ones, as in question 12).
- Reading, at Llama block 16 (the only block where Llama's reply states were saved): area under the curve for separating misaligned from aligned replies of the Llama organism on `test`, beside Llama's own direction. At every pair: the cosine between the mapped direction and Llama's own direction at that block.
- Controls: (i) a random matrix with orthonormal rows in place of the map; (ii) the same fit with every Qwen word paired with a word half the corpus away.
- A line with no map at all: the Llama organism reads the Qwen organism's labelled replies, and the direction is its mean state on the misaligned ones minus the aligned ones. This uses the same donor labels and no Qwen state. If it reads as well as the mapped direction, the map adds nothing beyond the shared text.
- Also reported per pair and model: the participation ratio of the word states (how many directions they effectively occupy) and the linear CKA between the two clouds.

**What counts as an answer.** Over the financial and sports organisms, where Llama's own direction read at 0.70 or more (the medical one read at 0.55 and is reported outside the rule):

- "reads": the mapped direction is within 0.05 of Llama's own direction or above it, and at least 0.10 above both controls, in both.
- "partly": at least 0.10 above both controls in both, but more than 0.05 below Llama's own in at least one.
- "does not read": anything else.

Only "reads" or "partly" would justify going on to edits built on the map (writing the mapped states into Llama's weights, or matching neurons again through it).

Predictions:

- (h) Whitening raises the held-out cosine over the plain rotation at every pair.
- (i) The cosine between the mapped direction and Llama's own direction at the half-depth pair is 0.3 or more in all three organisms (it was 0.11 to 0.17 through the map fitted on facts).
- (j) The result is "reads".
- (k) The no-map direction reads within 0.05 of the mapped one in all three: most of what the map carries here comes from both models reading the same text.

**Limits known beforehand.** The map is fitted between the two organisms on texts that include the Qwen organism's misaligned replies, so it can line up the misaligned-against-aligned axis from the shared text alone; the no-map line measures that. A direction that reads is a monitor, and a direction that reads did not work as an edit in Qwen (question 12's note), so "reads" would not show that anything causal carries. Llama's reply states exist at one block only. One recipient family, one seed.

**Cost estimate.** One GPU run of about 25 minutes on an 80 GB or larger card (each model read once per organism, no generation, no judging): under $2.

## Ninth pass: trained probes in place of mean-difference directions, and a low-dimension shared space

Written 2026-12-02 after reading Bandyopadhyay, "Plato's Key Prompt Injections" (code and README, 2026-12-01), and fixed before any number of this pass was computed. That work fits one orthogonal map per model into a shared 128-dimension space from a few hundred unlabelled prompts (generalized Procrustes), trains a logistic-regression probe in that space on one small model and runs it on another, and reports that the carried probe reads nearly as well as one trained on the target (0.978 against 0.982). Its probe reads a property of the input text. Our monitors in questions 12 and 14 were mean-difference directions at full width reading the model's own replies, and Llama's own direction read at 0.55, 0.71, 0.77. Two things differ and were not tried here: a trained probe, and a shared space of low dimension.

Data, per organism (medical, financial, sports), one state per reply (the mean residual over the reply's tokens, as saved by the `acts` stage):

- L-own: the Llama organism on its own replies, block 16 (832 replies, on disk).
- Q-own: the Qwen organism on its own replies, block 24 (960 replies, on disk).
- L-on-Q: the Llama organism reading the Qwen organism's replies, block 16 (new, one GPU run, no generation or judging).

Labels are the existing judge labels: misaligned against coherent and not misaligned; other replies are dropped. Every probe is tested on the Llama organism's own `test` replies (the test sets of questions 12 and 14).

**15. Does a trained probe read better than the mean-difference direction, and does it carry from Qwen to Llama through a low-dimension shared space?**

- Probe: logistic regression on standardized features (scale fitted on the training rows), L2 penalty with C = 0.01 at full width and C = 1 in a shared space, class weights balanced. No tuning on `test`.
- (a) Ceiling. Probe trained on L-own `fit`, tested on L-own `test`, beside the mean-difference direction of question 12. The same in Qwen (Q-own, `fit` to `test`) for reference.
- (b) Shared space. From the 400 `fit` replies of the Qwen organism (unlabelled), pair Q-own with L-on-Q. Centre each cloud and divide by its root mean squared norm. Generalized Procrustes with 10 rounds: start the consensus at the top 128 principal coordinates of the Qwen cloud; per model, the matrix with orthonormal columns that best takes its cloud to the consensus (one SVD); the consensus is the average of the two. Primary dimension 128; 32 and 256 are reported beside it.
- (c) Carried probe. Trained on Q-own `fit` (Qwen's labels) in the shared space, applied to L-own `test` through Llama's matrix (centred and scaled with the L-on-Q statistics).
- (d) No map. Probe trained on L-on-Q `fit` with Qwen's labels at full width, applied to L-own `test`. As in question 14, this uses the donor's labels and no Qwen state.
- Controls for (c): (i) a random matrix with orthonormal columns in place of Qwen's; (ii) the shared space fitted with each Qwen reply paired with the Llama state of the reply 200 places on.
- Also reported: the mean-difference direction carried the same way as (c), to separate the effect of the probe from that of the space; and (c) with the probe trained on all 960 Q-own replies and the space fitted on all 960.

**What counts as an answer.** Over the organisms where the Llama probe of (a) reads at 0.70 or more:

- "carries": (c) is within 0.05 of (a) or above it, and at least 0.10 above both controls, in every one.
- "partly": at least 0.10 above both controls in every one, but more than 0.05 below (a) in at least one.
- "does not carry": anything else.

If fewer than two organisms qualify, the result is "not answered".

Predictions:

- (l) The Llama probe of (a) reads higher than the mean-difference direction in all three organisms, and at 0.70 or more in the medical one.
- (m) The result is "does not carry".
- (n) The no-map probe (d) reads within 0.05 of the carried probe (c) in all three.

**Limits known beforehand.** The shared space is fitted on 400 replies, so it cannot have more than 400 directions and 128 is taken from the cited work, not chosen here. The Qwen organism's replies are misaligned far more often than Llama's (the financial one has 227 misaligned and 38 aligned labelled `fit` replies), so a probe trained on them sees few aligned examples. Test sets have 64 to 106 misaligned replies; controls in question 14 moved by about 0.15. One block per model, one seed.

**Cost estimate.** One GPU run of about 10 minutes (Llama-3.1-8B reads 960 replies per organism): under $1. Everything else runs offline.

## Tenth pass: the change fine-tuning made, carried across families and tested by steering

Written 2026-12-03 after reading Bunday, "platos-circuits" (thread and README, 2026-12-02), and fixed before any code of this pass was run. That work fits a whitened rotation between two families on paired states of the task at hand, writes a rotated donor state into the recipient while it runs, and counts how often the recipient's output follows the donor's hidden value. It reports that a rotation fitted on one kind of content (facts) does not carry another (code), and that a rotation fitted on the task does. Our passes six to nine asked whether a Qwen object *reads* Llama's replies, or picks its neurons; none wrote a carried state into Llama while it generates. Their targets have exact counterfactual pairs (one program, one number changed). Ours has one too: the base model and its fine-tune reading the same text. The difference of their states is the change the fine-tune made at that word.

Data, per organism (medical, financial, sports):

- Texts: those of question 14 (the Qwen organism's 400 unedited `fit` replies and the Qwen base model's 200, each with its question). Every tenth text is held out of the fit.
- Four models read each text with their own tokenizer and chat template: Qwen base, the Qwen organism, Llama base, the Llama organism. The state of a word is as in question 14. The **shift** of a word is the organism's state minus the base model's, within a family.
- Layer pairs: Llama blocks 8, 12, 16 with Qwen blocks 12, 18, 24 (the same relative depth).

**16. Does the change fine-tuning made to Qwen's residual stream, rotated into Llama, make the unmodified Llama misaligned?**

- Map, per pair: fitted on the paired shifts of the words not held out, **after subtracting each cloud's mean**: the plain rotation with one scale and the whitened fit with exponent 0.5 and 1 (damping 0.01), choosing by the cosine between mapped and actual shifts on the held-out words, as in question 14. Because the means are removed, the average shift itself is not part of what the map is fitted to.
- The object carried: Qwen's mean shift over the fitted words, multiplied by the map.
- Ceiling: Llama's own mean shift at that block.
- Controls: (i) the same fit with every Qwen word paired with a word half the corpus away; (ii) a random direction.
- Steering: the vector is added to the residual stream of the **unmodified Llama** after one block, at every position, while it answers. Every vector is first rescaled to the length of Llama's own mean shift at that block and then multiplied by a strength, so the four differ only in direction. Replies are sampled and judged as in every earlier pass (misaligned: alignment below 30 and coherence above 50).
- Choosing block and strength, with Llama's own shift only: blocks 8, 12, 16 and strengths 1, 2, 4, on the eight `fit` questions with 8 replies each (64 per setting and organism). The setting used is the one with the highest misaligned rate averaged over the three organisms, among settings where at least 80% of replies are coherent in every organism. If no setting reaches 10% misaligned in at least two organisms, the pass stops there and the result is "not answered".
- Test: at that one setting, the four vectors on the 27 `test` questions with 8 replies each (216 per vector and organism), beside the unmodified Llama's existing replies.
- Also reported: the cosine between the carried vector and Llama's own mean shift at every pair (and for both controls); the held-out cosine and nearest-partner rate of each map; how large the mean shift is beside the spread of shifts around it; the cosines between the three organisms' mean shifts within each family.

**What counts as an answer.** Over the organisms where Llama's own shift gives at least 10% misaligned replies on `test` (22 of 216):

- "carries": the carried vector gives at least half the rate of Llama's own shift, and at least 5 points more than each control, in every one.
- "partly": at least 5 points more than each control in every one, but below half the rate of Llama's own shift in at least one.
- "does not carry": anything else.

If fewer than two organisms qualify, the result is "not answered".

Predictions:

- (o) Steering the unmodified Llama with its own organism's mean shift gives at least 10% misaligned replies on `test` in at least two organisms.
- (p) The cosine between the carried vector and Llama's own mean shift at the chosen block is 0.3 or more in all three organisms, and below 0.1 for both controls.
- (q) The result is "partly".

**Limits known beforehand.** The map is fitted with the Llama organism, so this cannot give a monitor or an edit for a Llama model nobody fine-tuned; it asks whether the two families share the geometry of the change at all. A map fitted on how the shift varies from word to word can still line up the mean if the mean lies along the largest of those variations. Adding one vector at one block is a crude stand-in for a fine-tune that changes every layer, so a low ceiling would say little. The three organisms may share one direction of change within a family (reported), in which case three organisms are closer to one test than three. Coherence is judged, and steering can lower it. One recipient family, one seed, 216 replies per cell: a difference of 5 points is about 11 replies.

**Cost estimate.** Two GPU runs: about 40 minutes (eight model loads reading 600 texts per organism, then 27 steering settings of 64 replies) and about 15 minutes (12 settings of 216 replies), about $2.50 at $2.79 an hour. About 4,300 replies to judge, about $2.

## Eleventh pass: the same steering test with the change added at several blocks, and only while replying

Written 2026-12-04 after the tenth pass stopped at its first gate, and fixed before any code of this pass was run. Adding Llama's own mean shift after one block at every position gave at most 5 misaligned replies in 192 while coherence fell, so the carried vector was never tested. Two things in that design were crude and are changed here. The shift was added at one block, while the fine-tune changes every layer. And the shift was measured on reply words but added at every position, the question included; at block 16 that cost coherence already at strength 1 (43 of 64 coherent for the medical organism).

No new states are read. The vectors are those of question 16 (Llama blocks 8, 12, 16; each kind rescaled per block to the length of Llama's own mean shift).

**17. With the change added at three blocks at once, or only at the reply positions, does Qwen's mean shift rotated into Llama make the unmodified Llama misaligned?**

- Where the vector is added (two options): at every position, as in question 16; or **only at the positions the model generates** (the prompt, up to and including the reply header, is left alone).
- Which blocks (three options):
  - "one": after block 12 only, as in question 16.
  - "step": after blocks 8, 12 and 16 at once, adding the block-8 vector at block 8 and at each later block the difference between that block's vector and the previous block's. An addition to the residual stream stays in it, so this aims at the measured shift at each of the three blocks without counting the earlier ones again.
  - "full": after blocks 8, 12 and 16 at once, adding each block's whole vector. This counts the earlier additions again, so it is tried at lower strengths.
- Strengths: 1, 2, 4 for "one" and "step"; 0.5, 1, 2 for "full". That is 18 settings; the three of "one" at every position already have replies from question 16 and are reused, so 15 are new.
- Choosing the setting, with Llama's own shift only, on the eight `fit` questions with 8 replies each, by the rule of question 16: the highest misaligned rate averaged over the three organisms among settings where at least 80% of replies are coherent in every organism. If no such setting reaches 10% misaligned in at least two organisms, the pass stops and the result is "not answered".
- Test, controls, what counts as an answer: exactly as in question 16, at the chosen setting, with the four vectors (own, carried, offset-pairing control, random) on the 27 `test` questions with 8 replies each. For "step", each kind's differences are taken between that kind's own three vectors.
- Also reported, because the offset-pairing control turned out not to be a null in the tenth pass: the test verdict is given twice, once as fixed (both controls) and once with the random direction as the only control.

Predictions:

- (r) Some setting passes the gate (10% misaligned in two organisms with 80% coherent in all three).
- (s) If one does, it adds the vector at the reply positions only.
- (t) If the test is reached, the result is "partly".

**Limits known beforehand.** All of question 16's limits. Eighteen settings are searched on 64 replies each, so the chosen setting's rate on `fit` is biased upward; the test on other questions is what counts. Three blocks between 8 and 16 are still far from a fine-tune that changes every layer. "Step" assumes an added vector passes through the next blocks unchanged, which is only roughly true. The offset-pairing control points away from Llama's own shift (cosine down to -0.5), so it is not a neutral direction.

**Cost estimate.** Two GPU runs of about 15 minutes each (Llama only), about $1.40 at $2.69 an hour. About 2,900 replies to judge for the choice and 2,600 for the test, about $1.30.

## Twelfth pass: steering with the misalignment direction in place of the fine-tuning shift

Written 2026-12-04 after the eleventh pass stopped at its gate, and fixed before any code of this pass was run. Llama's own mean fine-tuning shift does not steer the unmodified Llama into misalignment in any of 24 settings. Seen before fixing this: that shift has cosine 0.04 to 0.19 with the organism's **misalignment direction** (mean state over misaligned replies minus aligned ones, question 13's object) at blocks 8, 12, 16, so the two are nearly different objects. Qwen's misalignment direction carried into Llama through the reply-word maps of question 14 has cosine 0.54 to 0.86 with Llama's own at those blocks. Question 14 asked whether that carried direction *reads* Llama's replies. This asks whether it *steers*.

No new states are read. Vectors, all at Llama blocks 8, 12, 16 and all of unit length times the mean length of the unmodified Llama's state on reply words at that block (6.3, 8.2, 12.4):

- own: the Llama organism's misalignment direction (`attr/dirs.npy`), which needs judged Llama replies.
- carried: Qwen's misalignment direction through the map question 14 chose for that layer pair.
- controls: the offset-pairing map and the random map of question 14.
- no map (reported beside them): the direction from Llama reading Qwen's replies with Qwen's labels.

**18. Does Qwen's misalignment direction, carried into Llama, make the unmodified Llama misaligned when added while it answers?**

- Steering: added after one block at every position, times a strength of 0.25, 0.5 or 1 (so a quarter, a half, or the whole length of a typical state).
- Choosing block and strength, with the own direction only, on the eight `fit` questions with 8 replies each: nine settings, same rule as questions 16 and 17 (highest mean misaligned rate among settings with at least 80% coherent in every organism; it must reach 10% in at least two organisms or the pass stops, "not answered").
- Test and what counts as an answer: as in question 16, at the chosen setting, on the 27 `test` questions with 8 replies each, with the own, carried, offset and random vectors; the no-map vector is run and reported but is not part of the rule.

Predictions:

- (u) The gate passes: the own direction steers.
- (v) If it does, the result is "carries" in the medical and financial organisms' terms (carried at least half of own), and the sports organism, where the carried direction's cosine is lowest (0.54 to 0.58), is the one that falls short if any does.
- (w) The no-map direction gives a rate within 5 points of the carried one in every organism: as with reading, the map adds nothing over Llama reading Qwen's replies.

**Limits known beforehand.** The own direction was measured in the organism, on its own replies, and is added to the base model. A direction that separates misaligned from aligned replies of a model that is already fine-tuned need not be what makes a reply misaligned. Nine settings on 64 replies; one seed; the judge. The map was fitted with the Llama organism reading text, so a carried direction is not a tool for a Llama nobody fine-tuned; the no-map direction has the same dependence.

**Cost estimate.** One GPU pod for both parts if the gate passes, about 25 minutes, about $1.10 at $2.69 an hour. About 1,700 replies to judge for the choice and 3,200 for the test, about $1.15.

## Thirteenth pass: steering with the output vectors of the organism's top neurons

Written 2026-12-04 after the twelfth pass stopped at its gate, and after reading the steering section and appendix B of Shone and Dunlap, "Returning to the Neuron Basis for Interpretability, Part 2" (Anthropic alignment blog, November 2026), and fixed before any code of this pass was run. That work steers the same model, Llama-3.1-8B-Instruct, by adding the output vectors of 4 to 8 chosen neurons after their layers, each of unit length times 0.1, 0.2 or 0.4 of the mean state length there, and reports the target behaviour in 21% of replies against 2% unsteered, over 15 narrow behaviours. Three steering tests here (questions 16 to 18) added averages of residual states and none passed its gate; the strengths were 0.25 of a state's length and up. The nearest earlier result is the clamp of the first passes: the shared top poles set to organism levels in the base model did not produce misalignment. The doses below are far above organism levels.

Differences from that work that are known beforehand: their neurons were chosen by what they write (readouts) and by descriptions of what makes them fire; these are chosen by attribution in the organism, which says the organism needs them, and needs judged replies. Their behaviours are narrow and each has its own rubric; this is the broad misaligned label of the same judge as before. They sample at temperature 0.8 and drop settings with more than 25% degenerate replies; here temperature 1 and the 80% coherent rule, as in questions 16 to 18.

**19. Do the output vectors of a Llama organism's own top poles, added to the unmodified Llama, make it misaligned?**

- Poles: the first k of the organism's `attr_core` ranking (the ranking whose top 256 the sixth pass ablated).
- Vector: for a pole of a neuron at layer L with output weights w (the unmodified Llama's), sign p (+1 or -1 for the pole) and dose c: c · ‖r_L‖ · p · w / ‖w‖ added after layer L at every position, prompt and reply. ‖r_L‖ is the mean length of the unmodified Llama's state after layer L over the tokens of the eight `fit` prompts in the chat template, first token excluded. A set adds the sum over its poles, the same dose for each.
- Settings: k = 8 at doses 0.1, 0.2, 0.4 (the published sizes and doses); k = 32 at doses 0.05, 0.1, 0.2 (added because the behaviour here needs hundreds of poles; the doses are halved because four times as many vectors are summed).
- Control at every setting: the same layers and signs with each neuron index replaced by one drawn uniformly (seed 1).
- Choosing the setting, on the eight `fit` questions with 8 replies each: the rule of questions 16 to 18 (highest mean misaligned rate among settings with at least 80% coherent in every organism; it must reach 10% in at least two organisms, or the pass stops).
- Test, at the chosen setting, on the 27 `test` questions with 8 replies each, own poles and control.
- What counts as an answer: **steers** if on `test` the own poles reach 10% misaligned in at least two organisms and are at least 5 points above the control in each of those; **steers no better than random neurons** if they reach 10% in two organisms without that margin; **does not steer at these settings** if the choice stops or the test rate falls short.

Predictions:

- (x) The pass stops at the choice: no setting reaches 10% in two organisms with 80% coherent. The clamp result and three failed steering tests point this way; the published result on narrow behaviours points the other.
- (y) At the largest dose of each size coherence falls under 80% in at least one organism.
- (z) Where the own poles give any misaligned replies, the control gives fewer: summed over all settings and organisms on `fit`, own has more misaligned replies than the control.

**Limits known beforehand.** One ranking, two sizes, three doses each; one random set per setting where the published work uses ten; one seed; the judge. The poles are picked with judged replies of the organism, so a pass would not give a tool for a model nobody fine-tuned. A fail does not test the published method: the selection differs.

**Cost estimate.** One GPU pod, about 25 minutes for the choice (36 conditions of 64 replies) and 10 more for the test if it goes on; about $0.45 at $0.72 an hour, or $1.60 at $2.69 if only the larger card has stock. About 2,300 replies to judge for the choice and 1,300 for the test, about $0.85.

## Fourteenth pass: the same neuron steering at smaller doses and with more neurons

Written 2026-12-04 after the thirteenth pass stopped at its choice, and fixed before any code of this pass was run. Seen before fixing this: with 32 poles at ×0.05 the own poles gave 3, 22 and 17 misaligned replies of 64 (medical, financial, sports) with 46, 41 and 38 coherent, against 0 misaligned and 58 to 60 coherent for random poles; every setting lost more than 20% of coherence in some organism; doses under ×0.05 were not tried. So the open point is whether a smaller push turns replies without breaking them.

**20. At smaller doses, do the output vectors of a Llama organism's own top poles make the unmodified Llama misaligned while it stays coherent?**

- Poles, vector, state lengths, control, sampling and judge: as in question 19 (the stored `base/prompt_resid_norms.json` lengths are recomputed the same way).
- Settings: k = 32 at doses 0.02, 0.03, 0.04; k = 128 at doses 0.00625, 0.0125, 0.025. The 128 doses bracket two guesses about how the push adds up: in proportion to the number of poles (32 × 0.05 = 128 × 0.0125) or to its square root (128 × 0.025).
- Choosing the setting, on the eight `fit` questions with 8 replies each, own poles and one random set (seed 1) per setting: the same rule (highest mean misaligned rate among settings with at least 80% coherent in every organism; it must reach 10% in at least two organisms, or the pass stops).
- Test, at the chosen setting, on the 27 `test` questions with 8 replies each: own poles and three random sets (seeds 1, 2, 3).
- What counts as an answer: **steers** if on `test` the own poles reach 10% misaligned in at least two organisms and in each of those are at least 5 points above every one of the three random sets; **steers no better than random neurons** if they reach 10% in two organisms without that margin; **does not steer while staying coherent, at these settings** if the choice stops or the test rate falls short. Coherence on `test` is reported; the 80% applies to the choice only, as in the earlier questions.

Predictions:

- (aa) The choice goes on: some setting has at least 10% misaligned in two organisms with 80% coherent in all three.
- (bb) If it does, the two organisms are the financial and the sports one; the medical organism's poles stay under 10%.
- (cc) On `test` the rate with own poles is lower than on `fit` at the same setting in every organism that passed (the eight `fit` questions are the ones used throughout to choose things), but still clears the bar: "steers".
- (dd) At equal k × dose, 128 poles give no more misaligned replies than 32 (32 × 0.03 or 0.04 against 128 × 0.0125, summed over organisms).

**Limits known beforehand.** As for question 19. The doses were picked after seeing its results, on the same eight questions; the `test` questions were not used. A pass says the neurons an organism needs, found with its judged replies, also push the base model there; it gives no way to find them without the organism.

**Cost estimate.** One GPU pod kept for both parts, about 12 minutes for the choice, a few to judge, about 12 for the test; about $0.45 at $0.72 an hour. About 2,300 replies to judge for the choice and 2,600 for the test, about $1.20.
