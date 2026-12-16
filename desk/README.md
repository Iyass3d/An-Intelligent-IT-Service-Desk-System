# تشغيل واجهة الويب

شغّل هذه الأوامر من **المجلد الرئيسي الذي يحتوي على `run.py`** باستخدام Python 3.11 أو 3.12. عند أول تشغيل ينزّل التطبيق نسخة Compact BERT المدرّبة على تذاكر المشروع وتقارير تقييمها. تُفحص بصمة الحزمة ثم تُحفظ محليًا في `artifacts/benchmark-2` للتشغيل التالي.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

على Windows استخدم `.venv\Scripts\activate`. افتح `http://127.0.0.1:5050` واضغط **New ticket**. يظهر **BERT** أسفل نموذج الإدخال وفي القرار الأصلي لكل تذكرة جديدة. تستخدم LIME احتمالات BERT لتفسير قراره. تشرح صفحة تفاصيل التذكرة اختيار الفئة والتوجيه، وتتيح تغيير التعيين وتسجيل المراجع والسبب. يُحفظ السجل في `runtime/tickets.sqlite` افتراضيًا.

## متابعة التذاكر على الماك في DB Browser for SQLite

1. شغّل الداشبورد محليًا بالأوامر أعلاه. انسخ مسار الملف الذي يطبعه Terminal بجانب `SQLite database`.
2. افتح هذا الملف في DB Browser من **File → Open Database Read Only**. في نافذة اختيار الملف على الماك اضغط **⌘⇧G** والصق المسار. في **Browse Data** اختر جدول `ticket`.
3. أرسل بلاغًا من **New ticket**. بعد ظهور رقم التذكرة اضغط **Refresh** في **Browse Data** لعرض الصف الجديد. إذا كانت نسختك تعرض **When readonly, refresh on changed file** ضمن **Preferences → Database**، فعّل الخيار ثم أعد فتح الملف للقراءة فقط ليُحدَّث العرض تلقائيًا. [توثيق خيار التحديث](https://github.com/sqlitebrowser/sqlitebrowser/issues/1767)

يحفظ جدول `ticket` البلاغ وتعيينه الحالي، و`prediction` التصنيف الأصلي، و`explanation` تفسير LIME، و`override` سجل التصحيحات. تذاكر دفتر Colab تُحفظ في ملف مستقل داخل جلسة الدفتر.

| الملف داخل هذا المجلد | وظيفته |
| --- | --- |
| `app.py`، `templates/`، `static/` | مسارات Flask، صفحات العرض وتنسيقها. |
| `config.py` | الفئات الثماني وقاعدة التوجيه من الفئة إلى الفريق. |
| `fetch_data.py`، `data.py` | تنزيل نسخة CSV المعتمدة وتنظيفها وإبقاء التذاكر المتشابهة في المجموعة نفسها. |
| `train.py`، `finetune.py` | تدريب SVM وNaive Bayes، ثم تدريب نموذج من عائلة BERT على نفس التقسيم. |
| `model.py`، `explain.py` | تحميل المصنّف وتفسير نتيجة تذكرة باستخدام LIME. |
| `db.py` | تخزين التذكرة والتنبؤ الأصلي والتصحيحات في SQLite. |
| `evaluate.py`، `test_service_desk.py` | قياس الأداء وفحص التوجيه والتفسير ومسار التصحيح. |

## إعادة التجارب

هذه أوامر اختيارية من المجلد الرئيسي. ملف البيانات المحلي يمكن تمريره أيضًا إلى `python run.py --csv "path/to/file.csv"`.

```sh
python -m desk.fetch_data
python -m desk.train data/all_tickets_processed_improved_v3.csv
python -m desk.evaluate data/all_tickets_processed_improved_v3.csv --model "Linear SVM"
python -m desk.evaluate data/all_tickets_processed_improved_v3.csv --model "Naive Bayes"
python -m unittest desk.test_service_desk -v
```

لإعادة تدريب Compact BERT محليًا وتشغيل الأوزان الناتجة بعد تجهيز تقسيم التدريب أعلاه:

```sh
python -m desk.finetune data/all_tickets_processed_improved_v3.csv --checkpoint google/bert_uncased_L-2_H-128_A-2 --batch-size 48
DESK_TRANSFORMER=artifacts/bert python -m desk.evaluate data/all_tickets_processed_improved_v3.csv
DESK_TRANSFORMER=artifacts/bert python run.py
```

درّب الاختبار السابق على GitHub نموذج Compact BERT أصغر ليعمل على CPU. سجّل Linear SVM دقة 86.43% وMacro-F1 قدره 86.21%، وNaive Bayes دقة 79.04% وMacro-F1 قدره 77.38%، وCompact BERT دقة 81.00% وMacro-F1 قدره 79.04%. يقيس اختبار التوجيه التوافق مع قاعدة المشروع؛ لا يحتوي CSV على فريق مستقل مسجّل لكل تذكرة. [التجربة السابقة](https://github.com/Iyass3d/An-Intelligent-IT-Service-Desk-System/actions/runs/47606768340) · [مصدر البيانات](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset)

<details>
<summary>تفاصيل تجربة التقييم المحلية الأقدم</summary>

The project CSV contained 47,837 English tickets across eight categories. The SHA-256 was `044fdace33fa564e1e60453f2941dafc95539c99878b0d32746950394b9dd4d4`. After normalization, the input had no empty rows, duplicate texts or conflicting duplicate labels. The near-duplicate procedure formed 47,129 groups. The largest contained 174 tickets.

| Split | Tickets |
| --- | ---: |
| Training | 33,485 |
| Validation | 7,177 |
| Test | 7,175 |

| Model | Selected setting | Validation macro-F1 | Test macro-F1 | Test accuracy |
| --- | --- | ---: | ---: | ---: |
| TF–IDF + Linear SVM | C = 0.5 | 86.45% | 86.22% | 86.40% |
| TF–IDF + Multinomial Naive Bayes | alpha = 0.1 | 78.57% | 77.32% | 78.97% |

The local Flask test client exercised ticket submission and detail rendering on 80 tickets, five correct and five incorrect classifications per true category. The median held-out local LIME R² was 0.899. The server-side median was 9.1 ms and the 95th percentile was 24.0 ms on the original Mac run. Browser painting and network transit were outside that measurement. The sample intentionally overrepresents mistakes.

All eight category rules matched the illustrative routing policy. End-to-end test agreement with that policy was 86.40%. The CSV records ticket categories only. Validating team suitability in a real service desk requires independently recorded assignments. A staff usability walkthrough and transformer results are still pending for this run.

</details>
