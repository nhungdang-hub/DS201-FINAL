
# TV2 — Best mT5-small

Selected configuration:
- Input: 1024 tokens
- Target: 64 tokens
- Learning rate: 3e-4
- Best epoch: 5
- Train: 24000 records
- Validation: 3000 records
- Precision during training: BF16
- Validation ROUGE-L (Greedy): 0.26967994370236054

The model was selected on validation only.
The test set has not been evaluated.

## Inference

Use the environment versions in runtime_versions.json.
The package contains model weights and tokenizer assets.
No Internet access is required after dependencies are installed.

Example:

    from inference import load, predict
    model, tokenizer = load("/path/to/mt5_best_tv2")
    predictions = predict(
        model,
        tokenizer,
        ["Vietnamese news article"],
        num_beams=5
    )

For decoding experiments, compare beams 1, 3 and 5
on the same validation records.

Preserve input length 1024 and max_new_tokens 64.
