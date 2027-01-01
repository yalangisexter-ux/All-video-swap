# Anniversary Face Swap — generic tool

Swap faces in **any video** with **any reference dataset**, using the pipeline
that produced the anniversary v17–v19 videos (Satya / Indu sets).

## Dataset structure

One folder per person, reference photos inside. Nothing personal is committed
to git (see `.gitignore`):

```
dataset/
  person_a/   front.jpg  three_quarter.jpg  profile.jpg
  person_b/   front.jpg  ...
target.mp4
```

Tips: 3–6 clear photos per person, one sharp frontal close-up (it becomes the
fixed identity reference), no sunglasses, crop out phone/app UI and black bars.

## Local usage

```bash
pip install -r requirements.txt   # GPU: onnxruntime-gpu; CPU: onnxruntime
python face_swap.py --check --video target.mp4 --dataset dataset
python face_swap.py --video target.mp4 --dataset dataset --output swapped.mp4
```

Explicit persons / mapping / options:

```bash
python face_swap.py --video target.mp4 \
  --person alice=refs/alice --person bob=refs/bob \
  --output swapped.mp4 --model inswapper --upscale 3 \
  --protect 0-28,628-704 --ramp 255-270 --partial-face soft
```

Or a JSON config: `python face_swap.py --config examples/config.json`
(CLI flags override the file).

Target identities are clustered automatically and assigned to persons in the
order given (largest total face area first). If the assignment is wrong, check
the printed cluster list and pin it with `--map alice=1 --map bob=0`.
People who match no lead cluster (neighbours, background) are never swapped.

## Kaggle usage

1. Create a Kaggle dataset containing `target.mp4` + `dataset/person_a/...`,
   `dataset/person_b/...` (or upload this repo's `dataset/` layout).
2. Open `notebooks/kaggle_face_swap.ipynb`, attach the dataset, enable GPU
   (T4 x2) + internet, edit the CONFIG cell, Run All.
3. Download `swapped.mp4` + the QA folder from the notebook output.
4. Run one identity set per kernel run and let it finish uninterrupted —
   pushing a new notebook version cancels the running one, and cancelled
   runs publish no outputs.

## Models

| model | notes |
|---|---|
| `inswapper` (default) | inswapper_128_fp16. Best identity similarity in our tests (~0.90), stable. |
| `hyperswap` | HyperSwap 1b 256. Sharper detail / facial hair, lower identity sim (~0.82), experimental adapter. |

## Anti-flicker / ghost rules (learned the hard way, v15–v19)

- **One fixed identity embedding per person** (best frontal ref). Switching
  front/3q/profile refs by pose caused sudden face changes.
- **No temporal-hold, deflicker blending, or gap-fill overlays** — blending a
  previous frame over the current one creates ghost dual faces (moon ghost,
  double nose/lips on cheek).
- Short detection gaps (≤5 frames, same scene) are filled by **landmark
  interpolation on the current frame only**.
- **No per-frame Real-ESRGAN/GPEN/colour-match** — plastic/mask look + flicker.
  Upscale is deterministic Lanczos (`--upscale`).
- Huge clipped partial faces (eye close-up, phone profile): `--partial-face
  skip` (clean original) or `soft` (alpha ≈0.32). Full swap warps/melts them.
- If a swap must start mid close-up, use `--ramp START-END` for a smoothstep
  alpha ramp — an abrupt start is the visible sudden nose transition.
- Protect neighbour/background ranges with `--protect`, and always check the
  QA output: `qa_metrics.json` (coverage + per-second flicker swap-change,
  lower = stabler) and `qa_sheet.jpg` (original vs swapped, 1 frame/sec).
  Watch the worst-flicker seconds and every scene transition before calling
  a video final. Identity is approximated from an embedding — never claim
  100% identical without checking against the references.

## Files

- `face_swap.py` — CLI tool (local + Kaggle)
- `notebooks/kaggle_face_swap.ipynb` — Kaggle template
- `examples/config.json` — example config
- `dataset/` — put your reference folders here (git-ignored)
- `notebook/`, `scripts/` — original anniversary pipeline, kept for history
