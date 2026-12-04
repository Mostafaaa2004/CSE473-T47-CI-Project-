In the upgraded madgan frontend, mg.run() and mg.run_study() should support overrides directly in both nested-dict and dotted-key forms (plus --override / -o on the CLI):

python
# 1) Single run with dotted or nested overrides
result = mg.run(
    "configs/m1_vae_default.yaml",
    overrides={
        "run_id": "m1_vae_b4_debug",  # avoid colliding with the canonical run_id
        "model.latent_dim": 64,
        "loss.beta": 4.0,
        "train.epochs": 5,
    },
    member="mohammed",
)
# 2) Or pass a loaded/modified config dict directly (Level 1 -> Level 1.5)
cfg = mg.load_config("configs/m1_vae_default.yaml", overrides={"loss": {"beta": 4.0}})
result = mg.run(cfg, member="mohammed")

One important guardrail for madgan: Because runs resume/skip based on results/artifacts/<run_id>/done.json, if you pass overrides without overriding run_id, mg.run() should either warn or auto-append a deterministic short hash/suffix to run_id so ad-hoc experiments never collide with or overwrite canonical Milestone 1/2 run records.


Colab Cell 1 (BRANCH + %autoreload 2): Eliminates the worst Colab friction (restarting runtime and reloading imagenet10_64x64.npz after small .py edits).
Session dataset cache (_SESSION_NPZ_CACHE keyed by (path, size, mtime_ns)): Smart optimization—just place it inside ImageNet10DataModule (or load_npz_dataset(..., cache=True)) so Level 2 Python code gets the same speedup without hidden global state in runner.py.
only= sweep filtering + partial=True return: Much safer than failing when only 1 of 4/6 runs has done.json.
status() & finish(run_id): Ideal for Colab disconnects or manual early stops once curves plateau, and directly supports the Project Brief's auditability rules (runs/*.json, checkpoints.csv, done.json).
