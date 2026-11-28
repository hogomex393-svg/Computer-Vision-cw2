# Camera adaptation code

`adapt_partial_head.py --region-balanced` reproduces the V4 procedure from S1. It freezes the encoder, updates the final refinement block and classifier for 300 steps, and uses partial interior labels. Pixels outside the rectangles are ignored by supervised cross entropy and constrained by the baseline output. The labelled frames are under `source/`; the training script writes resolved paths when rerun.

Run from the repository root with the **host training** Python environment:

```bash
python adaptation/adapt_partial_head.py --region-balanced
python adaptation/evaluate_partial_candidate.py --region-balanced
python adaptation/export_experimental_candidate.py --region-balanced
```

Copy this directory before rerunning if you want to preserve the supplied V4 fitting outputs. `partial-occlusion-region-v4/` holds the delivered V4 checkpoint and export. `check_runtime_and_context.py` contains the fixed-cup background intervention. `public_preview_regression.py` uses the saved public result figures for qualitative regression.

Other files retain the research utilities from development. `compare_teacher_student.py` additionally needs T and S3 checkpoints from a completed training run, while `check_candidate_integrity.py` expects all four historical candidate directories. `board_replay_compare.py` is the original board-layout recording utility, not the portable entry point. Use `deployment/run_live.sh` for the packaged application. V1–V4 are successive diagnostic adaptations, separate from the controlled S0–S3 ablation.
