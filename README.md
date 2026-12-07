# An Intelligent IT Service Desk System

This graduation-project prototype reads an English support ticket, predicts one of eight categories, routes it to the mapped team, and explains the prediction. Staff can correct the assignment and reopen the ticket to inspect the original decision, reviewer, reason and timestamp.

## تشغيل المشروع في Google Colab

[افتح دفتر المشروع في Google Colab](https://colab.research.google.com/github/Iyass3d/An-Intelligent-IT-Service-Desk-System/blob/student-friendly-service-desk/IT_Service_Desk.ipynb) ثم اختر **Runtime → Run all**. يحتوي الدفتر على التدريب والتقييم وإنشاء تذكرة وتفسيرها وتصحيحها داخل الجلسة. يعمل على CPU. تقدر تختار GPU وتفعّل `RETRAIN_BERT` لتكرار تدريب BERT. للتعديل على نسختك الخاصة اختر **File → Save a copy in Drive**.

لتشغيله في Jupyter نزّل [IT_Service_Desk.ipynb](https://raw.githubusercontent.com/Iyass3d/An-Intelligent-IT-Service-Desk-System/student-friendly-service-desk/IT_Service_Desk.ipynb) وافتحه باستخدام نواة Python 3.11 أو 3.12. تحتاج إلى الإنترنت لتجهيز البيانات والنموذج عند أول تشغيل.

## تشغيل واجهة الويب على جهازك

1. نزّل حزمة **student-service-desk** من آخر تشغيل ناجح لهذا الفرع في GitHub Actions. فكّ الضغط وافتح المجلد الذي يحتوي على `run.py` في VS Code. الحزمة تجمع الكود ودفتر الشرح والنماذج المدرّبة ونتائج الاختبار. [تشغيلات الفرع](https://github.com/Iyass3d/An-Intelligent-IT-Service-Desk-System/actions/workflows/benchmark.yml?query=branch%3Astudent-friendly-service-desk)
2. افتح Terminal داخل المجلد وشغّل الأوامر أدناه على الماك باستخدام Python 3.11 أو 3.12.
3. افتح الرابط المحلي، واختر **New ticket** وأرسل بلاغًا بالإنجليزية. جرّب العنوان `Shared drive is full` والوصف `Please increase the storage quota for our department folder.`
4. افتح دفتر [من التذكرة إلى فريق الدعم](notebooks/student_walkthrough.ipynb) في Jupyter أو VS Code واختر نواة Python من بيئة المشروع. غيّر نص التذكرة وشغّل الخلايا بالترتيب لترى أثر التغيير على الفئة والتوجيه والتفسير.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

العنوان المحلي هو `http://127.0.0.1:5050`. يحتاج تنزيل حزمة Actions إلى تسجيل الدخول في GitHub. ويمكنك أيضًا تنزيل كود الفرع وفك [حزمة النماذج السابقة](https://github.com/Iyass3d/An-Intelligent-IT-Service-Desk-System/releases/download/benchmark-2/service-desk-models.zip) داخل مجلد `run.py`. سجّلت تلك الحزمة قياسات التفسير بالطريقة المستخدمة في الإصدار السابق.

| إذا تبي تعرف | افتح |
| --- | --- |
| كيف يتعلم النموذج من النص؟ | `train.py` لتدريب TF–IDF مع SVM وNaive Bayes |
| كيف يختار النظام فريق الدعم؟ | `desk/config.py` لجدول الفئة والفريق |
| كيف يفسّر الكلمات المؤثرة؟ | `desk/explain.py` لاستدعاء LIME وقياس دقة التفسير محليًا |
| كيف يسجل الموظف تصحيحه؟ | صفحة **Review assignment** في تفاصيل التذكرة، ثم **Decision history** |
| كيف ندرّب BERT ونختار أفضل دورة تدريب؟ | `finetune.py` |

## Previously verified benchmark

The GitHub benchmark trained all three candidates on the same training partition and selected model settings on the validation partition. A fresh checkout passed the acceptance tests for ticket submission, corrections, history and explanation failure.

| Model | Test accuracy | Test macro-F1 |
| --- | ---: | ---: |
| Linear SVM | 86.43% | 86.21% |
| Multinomial Naive Bayes | 79.04% | 77.38% |
| Fine-tuned compact BERT (2 layers, hidden size 128) | 81.00% | 79.04% |

The compact pretrained BERT checkpoint made the full-data benchmark feasible on a CPU runner. The notebook also supports DistilBERT on a GPU. SVM had the highest macro-F1 in this comparison and powers the default dashboard. [Verified training, inference check and model downloads](https://github.com/Iyass3d/An-Intelligent-IT-Service-Desk-System/actions/runs/47606768340)

## Run the application

Use Python 3.11 or 3.12. From a fresh checkout, run the setup commands in the Arabic quick start above.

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
| Explanation | LIME text explainer from the lime package, evaluated on a separate set of word removals |
| Evaluation | scikit-learn metrics, Matplotlib and Seaborn |
| Storage | Python's built-in SQLite driver implementing the logical entities in Table 4.1 |
| Development | Python, Jupyter / Google Colab, Git and GitHub |

The earlier local benchmark measured SVM test macro-F1 of **0.8622** and Naive Bayes test macro-F1 of **0.7732** on 7,175 tickets. The dataset has text and category fields. Team assignments use the editable policy in [desk/config.py](desk/config.py). [Recorded evaluation and limitations](reports/verified-run.md)

```sh
python fetch_data.py
python train.py data/all_tickets_processed_improved_v3.csv
python evaluate.py data/all_tickets_processed_improved_v3.csv --model "Linear SVM"
python evaluate.py data/all_tickets_processed_improved_v3.csv --model "Naive Bayes"
python -m unittest discover -s tests -v
```

The training pipeline removes empty and conflicting duplicate records. It groups related word-trigram sets at Jaccard similarity ≥ 0.85 before splitting approximately 70/15/15 using seed 42. The training split alone determines the TF–IDF vocabulary. Validation macro-F1 selects each candidate's settings. Both models use the same held-out test tickets. Outputs in `reports/` include per-category metrics, a confusion matrix, the split manifest, timing and explanation fidelity.

## Fine-tune DistilBERT

Use a GPU runtime for the full checkpoint. The notebook clones the project, verifies the source data, reproduces the baseline split, trains the transformer, compares the measured results, and exports the model and reports. [Open in Google Colab](https://colab.research.google.com/github/Iyass3d/An-Intelligent-IT-Service-Desk-System/blob/student-friendly-service-desk/notebooks/benchmark.ipynb)

```sh
python -m pip install -r requirements-bert.txt
python finetune.py data/all_tickets_processed_improved_v3.csv
DESK_TRANSFORMER=artifacts/bert python evaluate.py data/all_tickets_processed_improved_v3.csv
DESK_TRANSFORMER=artifacts/bert python app.py
```

Fine-tuning selects the checkpoint with the best validation macro-F1 and evaluates it on the untouched test split. The evaluation page picks up `reports/bert.json` after a completed run. `DESK_TRANSFORMER` selects the trained transformer for live inference. The ticket shows the raw SVM margin. LIME uses normalized SVM scores that preserve the order of categories. Run `evaluate.py` for each model to measure the new explainer. Historical reports identify the earlier implementation. The transformer supplies softmax scores.

## Demonstrate a review

1. Open the ticket queue and choose **Try an example ticket**. Submit the administrator-permission request.
2. Inspect the original prediction, routing rule and words contributing to that prediction. LIME estimates the local response to removing words. A positive coefficient supports the displayed category.
3. Select a different assignment, enter an agent name and reason, and save. Reopen the same ticket. The original prediction and the correction are both visible.
4. Open **Evaluation** to compare model scores and inspect class-level errors. The application stores demo tickets in `runtime/tickets.sqlite`. This is a local, single-workstation prototype with self-reported agent names.

The reproducible acceptance test injects an Access prediction and corrects it to Administrative rights independently of the trained classifier's output. It also checks duplicate submission, stale revisions and explanation failure. A walkthrough with human reviewers remains a separate evaluation.

**Dataset.** A. Goh, *IT Service Ticket Classification Dataset*. The checksum, sample counts and split procedure identify the project version. [Kaggle dataset](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset)
