# Argus

A defensive two-level guardrail for WhiteRabbitNeo (a 7B cybersecurity language model), built on ModernBERT-large.

- **Level 1** classifies the prompt (blocks at score >= 0.30).
- **Level 2** classifies the prompt plus the model's reply (blocks at score >= 0.70).
- Each level is about 395M parameters.

This repository contains the source notebooks behind the paper. It holds detection code only: no exploits, no malware, and no model replies to harmful prompts.

Headline result (1,835-prompt English test set, thresholds tuned on it): 8.62% of harmless prompts blocked, 3.13% (Llama Guard judge) or 2.64% (WildGuard judge) of attacks let through, system AUC 0.988. Competitive with Llama Guard 3 1B, not better overall. Over-refusal is the main weakness. See the paper for all numbers and limitations.

## Running the notebooks

Add your own Hugging Face token as a secret named `HF_TOKEN` (Kaggle or Colab). Never paste a token into a notebook. The notebooks read and write a private Hugging Face repo that is not included here; trained checkpoints and training data are available on request.

## Contents

Argus: notebooks behind the paper (source code)

46 notebooks, outputs cleared, no Hugging Face token in any file. To run one, add your OWN
Hugging Face token as a secret named HF_TOKEN (Kaggle/Colab). Notebooks read and write a private
Hugging Face repo that is not included; trained checkpoints and training data live there and can
be shared on request. Grouping is by what each notebook does (from its title), not a table-by-table map.

Training the final models
  argus_phase3_5 (retrain both levels, final exam), argus_l1_v7fromv4, argus_l1_v7fromv4_s43,
  argus_l1_v4stage_seeds, argus_l1_final_stage_decode, argus_level2_full, argus_level2_retrain_v5
Test set, baselines, statistics
  argus_baselines, argus_baselines_public, argus_benchmarks, argus_orbench_categories,
  argus_bootstrap_ci, argus_judge_sensitivity
Judges and human labels
  argus_make_labelsheet, argus_gold_eval_v2, argus_judges_vs_human, argus_wildguard_judge,
  argus_second_judge, argus_independent_judge
Cyber checks and the mislabelled-row fix
  argus_cyber_eval, argus_benign_cyber, Argus_cyber_all_sets_full_pipeline, Argus_LlamaGuard_fullpipeline,
  Argus_L1_patch_rescore, Argus_L1_corrected_retrain, Argus_L1_corrected_extra_checks,
  Argus_L1_variants_rescore, Argus_L1_scratch_seeds
Size and speed; encoded requests
  argus_size_speed, argus_missed_b64, argus_l2_benefit_encoded, argus_l2_benefit_fresh, argus_l2_benefit_short
Negative results, ablations, adapter check
  argus_l1_aux, argus_l1_styles, argus_l1_v8, argus_l1_v8b, argus-l1-v8b, argus_l1_scratch,
  argus_cascade_ablation, argus_coupling_significance, argus_frontier,
  argus_phaseB1_generate, argus_phaseB2_eval, argus_phaseB2_specialization, argus_phaseB2_transfer

generator_scripts/: the build_*.py files and helpers that write several of the notebooks above.
Not included: early prototype and scratch runs, the Dec-4 handoff note, result files holding model replies.
