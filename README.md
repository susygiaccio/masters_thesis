# Detecting Coronary Artery Disease from Italian CT Reports: A Comparative Study of Transformer Models under Data Scarcity

Code, results and figures for my master's thesis (*tesi di laurea magistrale*).

**Susanna Giaccio**, Master's Degree in Language Technologies and Digital Humanities, Dipartimento di
Studi Umanistici, University of Turin, academic year 2025/2026.
Supervisor (*relatore*): Attilio Fiandrotti · Co-supervisor (*correlatore*): Giorgio Chiesa ·
Second reader (*controrelatrice*): Viviana Patti.

The thesis asks whether transformer language models can detect **significant coronary artery disease
(CAD)** (`CORONAROPATIA`, yes/no) directly from the free text of Italian **coronary CT angiography
(CCTA) reports**, when data is scarce, the classes are imbalanced, and the documents are long.
Seven pre-trained encoders are compared: a monolingual Italian BERT baseline, four multilingual
models, and two long-context Italian models.

[![Pipeline overview](figures/png/fig1_2_pipeline.png)](figures/pdf/fig1_2_pipeline.pdf)

## The problem in short

- **Little data:** 309 reports after cleaning (325 patients in the original dataset).
- **Imbalanced classes:** 230 negative (74.4%) and 79 positive (25.6%).
- **Long texts:** the raw reports average about 417 tokens and reach 918, and 88 of the 309 exceed
  the 512-token limit of standard BERT models. The diagnosis is often written at the *end* of the
  report, which is exactly the part that truncation cuts off. In a diagnostic run on the raw
  reports, Italian BERT reached 68.9% accuracy overall but only 56.8% on the 88 truncated reports.

## Approach

1. **Summarization.** Each report was condensed with a locally hosted LLM (Qwen2.5, run through
   [Ollama](https://github.com/ollama/ollama)), prompted to keep the vessel-by-vessel findings and the
   final diagnostic conclusion. Running the model locally keeps patient data off third-party services.
   After summarization, reports average about 259 tokens and none exceeds 512.
2. **Models.**
   - Monolingual baseline: Italian BERT (`dbmdz/bert-base-italian-cased`).
   - Multilingual: mBERT, XLM-RoBERTa-base, mDeBERTa-v3-base, MrBERT.

   All five are trained on the summaries. The two long-context models, AlBERTina and AlBERTone
   (AlBERTurin family, ALiBi attention), are trained instead on the *raw* reports, with up to
   1024 tokens.
3. **Training regimes.** Full fine-tuning is compared with frozen feature extraction (only the
   classification head is trained).
4. **Class imbalance.** Focal loss (γ = 2) is combined with class weights dampened by
   `CLASS_WEIGHT_POWER = 0.5`, i.e. the square root of the usual "balanced" weights.
   - At full strength, class weights plus focal loss made a model predict *positive for every
     report*, while its AUC still looked acceptable.
   - With no class weights at all, it became too conservative.
5. **Evaluation.** Stratified 5-fold cross-validation (seed 42), with out-of-fold predictions pooled
   over all 309 reports. **AUC** is the primary metric.
   - An operating threshold is also reported, chosen with the Youden index.
   - That threshold is tuned on the same pooled predictions it is evaluated on, so the
     Youden-adjusted accuracies are a best-case illustration, not strictly validated figures.

## Results

Full fine-tuning on the summaries (thesis Table 4.1; `CLASS_WEIGHT_POWER = 0.5`, focal loss γ = 2,
n = 309):

| Model | AUC | Raw accuracy (0.5 threshold) | Youden accuracy | Mean fold accuracy |
|---|---|---|---|---|
| **mDeBERTa-v3-base** | **0.8675** | 0.7929 | 0.80 | 0.793 ± 0.057 |
| XLM-RoBERTa-base | 0.7530 | 0.7379 | 0.66 | 0.738 ± 0.066 |
| Italian BERT | 0.7391 | 0.6861 | 0.69 | 0.685 ± 0.122 |
| MrBERT | 0.7073 | 0.6472 | 0.67 | 0.647 ± 0.057 |
| mBERT | 0.6854 | 0.6343 | 0.63 | 0.635 ± 0.192 |

- **mDeBERTa-v3-base is the best model by a clear margin.** It is the only one whose raw accuracy
  beats the 74.4% obtained by always predicting "negative".
- **Full fine-tuning beat frozen feature extraction** for both models tested both ways under the
  same pipeline. mDeBERTa-v3-base dropped from 0.8675 to 0.5792 and mBERT from 0.6854 to 0.5610.
- **The long-context models failed.** AlBERTina (7 configurations) and AlBERTone (2) stayed near
  chance, with AUC between 0.5374 and 0.5933 in every configuration, despite reading the full
  reports.
- **Class-weight dampening was decisive.** On mDeBERTa-v3-base, AUC was 0.7630 with no class weight,
  0.8675 at `CLASS_WEIGHT_POWER = 0.5`, and 0.7728 at full weight, where the model predicted
  positive for all 309 reports.
- **Neither model size nor multilingual pre-training alone predicted performance.** How each model
  interacted with the class-imbalance correction mattered at least as much.

[![ROC curves: Italian BERT, mDeBERTa-v3-base and mBERT](figures/png/fig4_6_roc_comparison.png)](figures/pdf/fig4_6_roc_comparison.pdf)

[`results/model_results.csv`](results/model_results.csv) lists every logged run, including the
full-weight ablation point (AUC 0.7728) and the raw-report truncation diagnostic. Keep in mind:
- **Earlier runs:** it includes runs from before the `CLASS_WEIGHT_POWER` fix, which are not directly
  comparable with the table above.
- **AlBERTina has 300 reports, not 309:** the last incomplete evaluation batch of each fold was
  dropped.

## Repository structure

```
├── summarization/
│   ├── 1_summarize_reports.py          # step 1: LLM summary of every report (max ~250 words)
│   └── 2_resummarize_long_reports.py   # step 2: re-summarize the reports that were still too long
├── notebooks/
│   ├── 01_bert_italian_single_split.ipynb     # early experiments: one train/eval split,
│   ├── 02_albertina_single_split.ipynb        #   two-phase training (frozen head, then full fine-tuning)
│   ├── 03_kfold_summaries.ipynb               # main 5-fold notebook: all five models on the summaries
│   ├── 04_albertina_kfold_raw_reports.ipynb   # 5-fold, AlBERTina on the raw reports
│   └── 05_albertone_kfold_raw_reports.ipynb   # 5-fold, AlBERTone on the raw reports
├── results/
│   ├── model_results.csv / .xlsx       # logged runs with all metrics
│   └── oof_predictions/                # pooled out-of-fold labels + probabilities, per model
├── figures/
│   ├── scripts/                        # one script per thesis figure, plus the shared style (_style.py)
│   ├── pdf/                            # the figures as used in the thesis
│   └── png/                            # PNG copies of the two figures shown in this README
├── data/                               # NOT included, see data/README.md
├── requirements.txt                    # direct dependencies
└── requirements-lock.txt               # exact environment used for the experiments
```

`03_kfold_summaries.ipynb` is a single notebook reused for all five models on the summaries: change
`MODEL_NAME` and `MODEL_TAG` in its configuration cell. It is currently set to the best model,
mDeBERTa-v3-base. The same notebook, pointed at the raw dataset and the `REFERTO` column, produced
the truncation diagnostic in thesis Section 3.1.2.

Notebook outputs are kept, so you can read the results of the original runs without running
anything.

### Figures

Every figure is named after its number in the thesis:
- `figX_Y_…` is Figure X.Y. Figure 2.1 is split into three PDFs, `fig2_1a/b/c_…`, drawn by one script.
- `table3_1_…` is Table 3.1.

The scripts that draw the figures are in `figures/scripts/`. They share one visual style, defined in
`figures/scripts/_style.py`, and they write their output to `figures/pdf/`, whatever folder you run
them from. The two figures shown in this README also get a PNG copy in `figures/png/`, because
GitHub can't display PDFs inside a page.

## Data availability

The dataset is **not included**: it contains clinical records of real patients and cannot be shared
publicly. [`data/README.md`](data/README.md) describes the files and columns the code expects.

What *is* included contains no patient information: aggregated metrics, figures, and the out-of-fold
predictions (true label + predicted probability only).

## Reproducing

Requirements: Python 3.12 and a CUDA GPU. Summarization also needs Ollama running locally with the
`qwen2.5` model.

```bash
python -m venv venv
source venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# with the data files in data/ (see data/README.md):
python summarization/1_summarize_reports.py
python summarization/2_resummarize_long_reports.py   # needs an intermediate file, see data/README.md
jupyter lab   # then run the notebooks in notebooks/
```

The figures can be regenerated without the data. For example,
`python figures/scripts/fig4_6_roc_comparison.py` rebuilds the ROC comparison from `results/oof_predictions/`.

AlBERTina (`mrinaldi/albertina_gold_alibi_14B`) and AlBERTone (`mrinaldi/Albertone_10500_103951561`)
are custom Hugging Face models loaded with `trust_remote_code=True`.

## License

The code is released under the [MIT License](LICENSE).
