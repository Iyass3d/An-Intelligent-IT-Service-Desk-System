# An Intelligent IT Service Desk System

This graduation-project prototype reads an English support ticket, predicts one of eight categories, routes it to the mapped team, and explains the prediction. Staff can correct the assignment and reopen the ticket to inspect the original decision, reviewer, reason and timestamp.

**Download the ready-to-run project.** The ZIP contains the application, three trained models, the split manifest, measured reports and tests. Extract it, install the dependencies below and run `python run.py`. [Download the project ZIP](https://github.com/Iyass3d/An-Intelligent-IT-Service-Desk-System/releases/download/benchmark-2/service-desk-project.zip)

## Verified benchmark

The GitHub benchmark trained all three candidates on the same training partition and selected model settings on the validation partition. A fresh checkout passed the acceptance tests for ticket submission, corrections, history and explanation failure.

| Model | Test accuracy | Test macro-F1 |
| --- | ---: | ---: |
| Linear SVM | 86.43% | 86.21% |
| Multinomial Naive Bayes | 79.04% | 77.38% |
| Fine-tuned compact BERT (2 layers, hidden size 128) | 81.00% | 79.04% |

The compact pretrained BERT checkpoint made the full-data benchmark feasible on a CPU runner. The notebook also supports DistilBERT on a GPU. SVM had the highest macro-F1 in this comparison and powers the default dashboard. [Verified training, inference check and model downloads](https://github.com/Iyass3d/An-Intelligent-IT-Service-Desk-System/actions/runs/47606768340)

## Run the application

Use Python 3.11 or 3.12. From a fresh checkout, run the following commands in the repository directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

Open http://127.0.0.1:5050 and select **New ticket**. On Windows, activate the environment with `.venv\Scripts\activate`. If trained artifacts are present, the first launch loads them immediately. Otherwise it retrieves the public dataset from Kaggle or the pinned mirror, verifies the exact CSV checksum, and fits the SVM and Naive Bayes models. Subsequent launches reuse the saved artifacts. If you already have the CSV or Kaggle requires sign-in, supply the file directly.

```sh
python run.py --csv "/path/to/all_tickets_processed_improved_v3.csv"
```

## Compare the models

| Component | Project implementation |
| --- | --- |
| Dashboard | Flask with HTML and CSS, one of the options in report Table 3.3 |
| Data preparation | pandas and NumPy, normalized duplicate detection, group-aware stratification |
| Classical models | scikit-learn TF–IDF with Linear SVM and Multinomial Naive Bayes |
| Transformer | Fine-tuning and inference using PyTorch and Hugging Face Transformers |
| Explanation | Local implementation of LIME text perturbations and a weighted ridge surrogate, with held-out local fidelity |
| Evaluation | scikit-learn metrics, Matplotlib and Seaborn |
| Storage | Python's built-in SQLite driver implementing the logical entities in Table 4.1 |
| Development | Python, Jupyter / Google Colab, Git and GitHub |

The earlier local benchmark measured SVM test macro-F1 of **0.8622** and Naive Bayes test macro-F1 of **0.7732** on 7,175 tickets. The dataset has text and category fields. Team assignments use the editable policy in [desk/config.py](desk/config.py). [Recorded evaluation and limitations](reports/verified-run.md)

```sh
python fetch_data.py
python train.py data/all_tickets_processed_improved_v3.csv
python evaluate.py data/all_tickets_processed_improved_v3.csv
python -m unittest discover -s tests -v
```

The training pipeline removes empty and conflicting duplicate records. It groups related word-trigram sets at Jaccard similarity ≥ 0.85 before splitting approximately 70/15/15 using seed 42. The training split alone determines the TF–IDF vocabulary. Validation macro-F1 selects each candidate's settings. Both models use the same held-out test tickets. Outputs in `reports/` include per-category metrics, a confusion matrix, the split manifest, timing and explanation fidelity.

## Fine-tune DistilBERT

Use a GPU runtime for the full checkpoint. The notebook clones the project, verifies the source data, reproduces the baseline split, trains the transformer, compares the measured results, and exports the model and reports. [Open in Google Colab](https://colab.research.google.com/github/Iyass3d/An-Intelligent-IT-Service-Desk-System/blob/main/notebooks/benchmark.ipynb)

```sh
python -m pip install -r requirements-bert.txt
python finetune.py data/all_tickets_processed_improved_v3.csv
DESK_TRANSFORMER=artifacts/bert python app.py
```

Fine-tuning selects the checkpoint with the best validation macro-F1 and evaluates it on the untouched test split. The evaluation page picks up `reports/bert.json` after a completed run. `DESK_TRANSFORMER` selects the trained transformer for live inference. SVM margins are displayed as margins. The transformer supplies softmax scores.

## Demonstrate a review

1. Open the ticket queue and choose **Try an example ticket**. Submit the administrator-permission request.
2. Inspect the original prediction, routing rule and words contributing to that prediction. LIME estimates the local response to removing words. A positive coefficient supports the displayed category.
3. Select a different assignment, enter an agent name and reason, and save. Reopen the same ticket. The original prediction and the correction are both visible.
4. Open **Evaluation** to compare model scores and inspect class-level errors. The application stores demo tickets in `runtime/tickets.sqlite`. This is a local, single-workstation prototype with self-reported agent names.

The reproducible acceptance test injects an Access prediction and corrects it to Administrative rights independently of the trained classifier's output. It also checks duplicate submission, stale revisions and explanation failure. A walkthrough with human reviewers remains a separate evaluation.

**Dataset.** A. Goh, *IT Service Ticket Classification Dataset*. The checksum, sample counts and split procedure identify the project version. [Kaggle dataset](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset)
