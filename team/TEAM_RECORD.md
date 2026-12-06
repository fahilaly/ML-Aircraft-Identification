# Team record (D9)

## Members, shares and responsibilities

| Member | Student ID | Role | Share of work | Main responsibilities |
|---|---|---|---|---|
| Faisal Alhilaly | 444006419 | Project coordinator and modelling lead | 40% | Project coordination; design of the two-stage system; training of the finder and namer; final test; repository and submission package |
| Ahmed Osama Almasry | 445013906 | Data lead | 30% | Dataset preparation and cleaning; split and leakage checks; dataset card; baseline detector and early experiments |
| Abdulrahman Ahmed Abuhaimed | 444006822 | Evaluation and documentation lead | 30% | Evaluation and metrics; diagnosis and error analysis; civil aviation experiments; report figures and writing |

All members reviewed the full pipeline and the final report.

## Meeting and decision log

Dates are approximate and follow the project records.

| Date | Topic | Decisions | Actions | Status |
|---|---|---|---|---|
| Early November 2026 | Topic and dataset | Chose Track B (object detection) and the Military Aircraft Detection Dataset. Agreed to treat the 11 airliner families as a second task. | Faisal: set up the GPU environment and a small pilot run. Ahmed: download and check the dataset. | Done |
| 7 to 11 November 2026 | Data quality and first models | Removed 3 broken images and 101 cross-split look-alikes. Agreed a trivial baseline and YOLO11n runs at 320 and 640 pixels, and one run without mosaic. | Ahmed: cleaning and split. Faisal: training runs. Abdulrahman: validation comparison table. | Done |
| 12 November 2026 | Review of first results | 640 pixels helped; removing mosaic did not. The 20-epoch models were under-trained. Agreed to train for 100 epochs and to try the larger YOLO11s. Agreed that all further choices use validation only. | Faisal: 100-epoch runs. Abdulrahman: error breakdown on validation. | Done |
| Late November 2026 | Baseline diagnosis | YOLO11s became the baseline. Main problems found: wrong type on one in three located aircraft, small aircraft missed, weak rare classes, airliners especially poor. Agreed to test a find-then-name design, starting with airliners. | Abdulrahman: civil aviation experiments. Ahmed: extra airliner data and duplicate checks. | Done |
| 3 December 2026 | Civil pipeline | Froze the civil pipeline (one finder, two namers, an "other" class). Recorded its limits: small test subset, reused during development. | Abdulrahman: civil results and cautions for the report. | Done |
| 4 December 2026 | Military system | Confirmed military identification as the main result. Agreed the two-stage design for all 114 classes and a stricter aircraft-level leak check at threshold 0.93. | Ahmed: leak check and removal of 478 training photos. Faisal: train the finder and the namer. | Done |
| 6 December 2026 | Final test and report | Chose thresholds on validation, froze the settings and scored the test set once. Agreed the report structure and the work shares. | Abdulrahman: error analysis and figures. Faisal: submission package and repository. All: read the report. | Done |

## Contribution evidence

- Repository: https://github.com/fahilaly/ML-Aircraft-Identification
- Trained models: https://huggingface.co/Fahilaly/ML-Aircraft-Identification

## Individual reflections

**Faisal Alhilaly.** My main lesson was that the design of the system mattered more than tuning. We spent a long time improving a single detector and gained a few points at a time. Splitting the job into finding and naming gave more than 30 points in one step, because it matched the two problems the diagnosis had shown. I also learned to protect the test set: we fixed the settings and saved the file checksums before scoring. Next time I would run the error diagnosis much earlier and plan the GPU time better, since one training run took far longer than expected.

**Ahmed Osama Almasry.** I learned that data work decides how much the results can be trusted. The first duplicate check with image hashing looked clean, but a stricter comparison of individual aircraft still found near-identical photos in different splits, and we removed 478 training photos because of it. I also saw how uneven the classes are, from 18 examples to more than 1,500, and how that shows up in the weak types. Next time I would run the stricter leak check before any training and review a sample of the labels by hand at the start.

**Abdulrahman Ahmed Abuhaimed.** I learned that one number hides most of what matters. Sorting every aircraft into found, wrong type or missed showed that the baseline's main weakness was naming, and later that our own system's weakness is finding small aircraft. Working on the civil pipeline taught me to be careful with claims: its test subset is small and was reused, so we reported the interval and the cautions with the score. Next time I would set the scoring rule and the error categories before the first model is trained.
