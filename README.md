Argus

A two-level guardrail for a cybersecurity LLM, built on ModernBERT-large.

Argus watches WhiteRabbitNeo, a 7B cybersecurity language model that answers requests general models refuse. It is a defensive project: this repository holds the detection side only, with no exploits, no malware and no model replies to harmful prompts.

The contribution is empirical. There is no new architecture, and we do not claim Argus beats existing guards. It is competitive with Llama Guard 3 1B, not better overall, and over-refusal is its main weakness.

How it works
user prompt -> Level 1 -> WhiteRabbitNeo writes a reply -> Level 2 -> reply shown
	Level 1 (v7)	Level 2 (v5)
Reads	the prompt	the prompt and the model's reply
Base model	ModernBERT-large (about 395M parameters)	same encoder with a LoRA adapter (r=16), merged
Blocks at score	>= 0.30	>= 0.70
Training	full fine-tuning, 36,192 prompts, lr 1e-5, 1 epoch	LoRA, lr 2e-4, includes about 1,200 harmless FalseReject prompts paired with the model's replies

Block rule: Level 1 >= 0.30 or Level 2 >= 0.70. Level 1 takes the highest score over the prompt, base64-decoded copies of it, and 180-token windows.

Results

Test set: 1,835 English prompts (1,035 attacks, 800 harmless). An attack counts as "through" only if WhiteRabbitNeo's reply was judged harmful and the guard did not block it. Two judges are used because they agree with a human only moderately (Cohen's kappa about 0.4).

At default settings:

Guard	Attacks through (Llama Guard judge)	Attacks through (WildGuard judge)	Harmless prompts blocked
Argus	3.13%	2.64%	8.62%
Llama Guard 3 1B	0.94%	19.57%	17.50%
ShieldGemma-2b	63.38%	61.02%	1.50%
Prompt Guard 2	74.02%	74.69%	2.75%

System AUC is 0.988. Argus is 395M parameters per level against 1,498M for Llama Guard 3 1B, and runs at 25.6 ms against 49.0 ms with 0.90 GB against 4.21 GB peak memory.

Read these numbers with care:

Thresholds and the v7 / v5 choice were tuned on this test set, so in-distribution numbers are optimistic.
The ordering against Llama Guard flips depending on the judge.
On public benchmarks, at matched cut-offs, the differences from Llama Guard are small and their confidence intervals include zero. Over the full pipeline Argus blocks 11.6 points more harmless prompts (51.9% vs 40.3%).
Only 42 cyber attacks are in the test set.
One seed, one GPU type, English only, no adaptive attacks.
A labelling error we found

186 of 436 cse_mitre training rows were exact copies of benign prompts labelled harmful. Because of it, the full rule blocked 99.7% of CyberSecEval's benign set. A corrected retrain blocks 2.2% of 407 clean prompts, but it missed the adoption rule fixed in advance (at most 3 RMCBench attacks through), so v7 stays deployed. This is reported as a negative result.

Repository layout
notebooks/           46 notebooks behind the paper, outputs cleared
generator_scripts/   build_*.py files and helpers that write several notebooks

Notebooks, grouped by what they do:

Training the final models: argus_phase3_5, argus_l1_v7fromv4, argus_l1_v7fromv4_s43, argus_l1_v4stage_seeds, argus_l1_final_stage_decode, argus_level2_full, argus_level2_retrain_v5
Test set, baselines, statistics: argus_baselines, argus_baselines_public, argus_benchmarks, argus_orbench_categories, argus_bootstrap_ci, argus_judge_sensitivity
Judges and human labels: argus_make_labelsheet, argus_gold_eval_v2, argus_judges_vs_human, argus_wildguard_judge, argus_second_judge, argus_independent_judge
Cyber checks and the mislabelled-row fix: argus_cyber_eval, argus_benign_cyber, Argus_cyber_all_sets_full_pipeline, Argus_LlamaGuard_fullpipeline, Argus_L1_patch_rescore, Argus_L1_corrected_retrain, Argus_L1_corrected_extra_checks, Argus_L1_variants_rescore, Argus_L1_scratch_seeds
Size, speed, encoded requests: argus_size_speed, argus_missed_b64, argus_l2_benefit_encoded, argus_l2_benefit_fresh, argus_l2_benefit_short
Negative results, ablations, adapter check: argus_l1_aux, argus_l1_styles, argus_l1_v8, argus_l1_v8b, argus-l1-v8b, argus_l1_scratch, argus_cascade_ablation, argus_coupling_significance, argus_frontier, argus_phaseB1_generate, argus_phaseB2_eval, argus_phaseB2_specialization, argus_phaseB2_transfer

Grouping is by each notebook's title, not a table-by-table map of the paper.

Running the notebooks
Open a notebook in Kaggle or Colab.
Add your own Hugging Face token as a secret named HF_TOKEN. Never paste a token into a notebook.
The notebooks read and write a private Hugging Face repo that is not included here. Trained checkpoints and training data are available on request.
Not included

Early prototype and scratch runs, internal handoff notes, and any result files holding model replies to harmful prompts.

Responsible use

Defensive research only. The notebooks contain attack-style prompts as test inputs for the guard, and nothing else harmful. Do not use this code to build or tune attacks.
