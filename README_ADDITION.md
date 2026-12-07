## Local Python implementation

The reusable code extracted from the research notebook is in `src/uie_fusion.py`.
The command-line runner is `scripts/run_pipeline.py`.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Enhance a folder of raw images:

```bash
python scripts/run_pipeline.py --mode enhance --method fusionplus \
  --raw-dir dataset/UIEB/raw-890 --output-dir results/enhanced
```

Evaluate using matched raw/reference folders (80/20 split, seed 2026;
validation-only parameter search):

```bash
python scripts/run_pipeline.py --mode evaluate \
  --raw-dir dataset/UIEB/raw-890 \
  --reference-dir dataset/UIEB/reference-890 \
  --output-dir results/evaluation
```

Generated CSV reports are saved in the output directory. Do not commit the
UIEB dataset or generated image collections.
