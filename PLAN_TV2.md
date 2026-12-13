# TV2 — mT5-small implementation plan

Status: I02–I05 source implemented; partial offline verification. No pretrained or real-data training performed in this delivery.

1. Use the existing I01 `load_data()` at the pinned revision. Rerun I01 regression in the checkout.
2. Install separate `requirements-mt5.txt`; do not change TV1 environment. Run pip check and record GPU/software.
3. Run all offline tests, including randomly initialized official tiny mT5 and ROUGE library parity.
4. Inspect the pinned tokenizer/model; confirm config, parameters, tensor shapes, CE, gradients, generation.
5. Run smoke (4/2); verify checkpoints and prediction schema. Run overfit32 on train only; inspect loss and memorization without treating it as validation.
6. Run pilot (1,000/200); verify checkpoint resume and choose hardware-safe settings using validation only.
7. Freeze choices and manually opt in to full training. Compare decoding on validation only. Final test once on frozen checkpoint/decoding after RCC approval.

All outputs stay in outputs/mt5 or checkpoints/mt5 (including persistent external storage). No changes to I01, TV1, TV3, shared dataset or repository history. No test-set tuning.
