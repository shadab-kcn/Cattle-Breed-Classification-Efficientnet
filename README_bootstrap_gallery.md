# Bootstrap the facial recognition gallery

Why this exists: the enrollment behavior you saw isn't a bug -- the
identification checkpoint is closed-set (trained on a fixed 44-cow
softmax head), so the pipeline repurposes it as an embedding extractor
and matches against a gallery of stored embeddings instead. That gallery
starts empty. None of the 44 training cows' identities are pre-loaded --
enrollment is the only thing that populates the gallery, which is why
Identify returned "0.00% similarity" on a completely fresh database.

This script does that enrollment for you in bulk, from the same
ImageFolder layout (`<train_dir>/<cow_id>/*.jpg`) your
`train_cow_identification_multiseed.ipynb` already used, so you don't
have to click through the UI 44 times before your demo.

## Usage

```
python scripts/bootstrap_enroll_gallery.py /path/to/your/train_folder
```

- Enrolls up to 8 images per cow (plenty for a good embedding; more
  doesn't help much and just slows this down).
- Safe to re-run -- already-enrolled cows are skipped with a clear
  [SKIP] line, not an error.
- Tested end-to-end: after running it, `pipeline.identify()` on one of
  the enrolled cows' own images returns `is_known=True` with the correct
  `cow_id` and similarity 1.0.

## Suggested demo flow after running this once

1. **Identify** tab -> upload a photo of one of the bootstrapped cows ->
   instant match, shows the whole animal-centric idea working.
2. **Enroll New Cow** tab -> live-enroll a cow that was genuinely never in
   training (or a held-out image folder if you have one) -> demonstrates
   the open-set "new cow" capability that a plain closed-set classifier
   couldn't do.
