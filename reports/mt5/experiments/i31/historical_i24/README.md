# TV2 mT5 handoff
Selected: input 512, LR 3e-4, epoch 5, seed 42. Quality leader: input 1024. Selection follows group rule after five candidates scored on validation with beam 4; paired CI contains zero. Not a demonstration of equivalence. Three other checkpoints are reruns after loss; original 512 and 1024 retained. Training history uses old greedy metric, not the new TV1 metric. No test evaluation. 64 max_new_tokens, no sampling, length penalty 1.0.

Inference: `from inference import generate_headline; print(generate_headline(article))`. Default GPU BF16 if supported, otherwise CPU FP32 (not identical numerical protocol). Dependencies and exact runtime in runtime_versions.json.

Review_40 compares predictions to references only. Factual consistency needs original article review, separately exported locally by I24.
