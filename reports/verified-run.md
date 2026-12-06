# Recorded local evaluation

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
