# PharmaSignal AI

## Grounded Safety Investigation

**Drug:** Busulfan

**Outcome:** Acute Liver Injury

**Control:** `1333357__500000301`

**Evaluation period:** 2026 Q1

**Review route:** `EXTENDED_REVIEW`

**Regulatory retrieval status:** `KEYWORD_EVIDENCE_FOUND`

> Research decision-support report only. Human pharmacovigilance review is mandatory. Causality and clinical relevance have not been established.

## Evidence coverage

| Measure | Coverage |
|---|---:|
| Selected claims | 26/26 |
| Mandatory claims | 13/13 |
| Selected actions | 8/8 |
| Mandatory actions | 7/7 |
| Unique evidence references | 24 |

## Selected observations

### 1. HUMAN\_REVIEW

**Claim ID:** `CLM-HUMAN-REVIEW`

**Requirement:** Mandatory

Human pharmacovigilance review is mandatory. Causality has not been established. Clinical relevance has not been validated.

**Evidence:** `LIMITATIONS-001`, `REVIEW-001`

### 2. STATISTICAL\_EVIDENCE

**Claim ID:** `CLM-IC`

**Requirement:** Mandatory

The outcome-level IC is 0.0727. The implemented IC definition is: Unshrunk log2 observed-to-expected ratio.

**Evidence:** `STAT-IC`

### 3. MACHINE\_LEARNING

**Claim ID:** `CLM-ML-GB`

**Requirement:** Mandatory

Gradient Boosting produced a model score of 0.6015 and predicted label 1 at a classification threshold of 0.50.

**Evidence:** `ML-GB`

### 4. MACHINE\_LEARNING

**Claim ID:** `CLM-ML-LR`

**Requirement:** Mandatory

Logistic Regression produced a model score of 0.0970 and predicted label 0 at a classification threshold of 0.50.

**Evidence:** `ML-LR`

### 5. MACHINE\_LEARNING

**Claim ID:** `CLM-ML-RF`

**Requirement:** Mandatory

Random Forest produced a model score of 0.4240 and predicted label 0 at a classification threshold of 0.50.

**Evidence:** `ML-RF`

### 6. MODEL\_AGREEMENT

**Claim ID:** `CLM-MODEL-AGREEMENT`

**Requirement:** Mandatory

The models disagree. Positive model votes: 1; negative model votes: 2. The model score range is 0.5045. Agreement or disagreement does not establish clinical safety or causality.

**Evidence:** `AGREEMENT-001`, `ML-LR`, `ML-RF`, `ML-GB`

### 7. STATISTICAL\_EVIDENCE

**Claim ID:** `CLM-PRR`

**Requirement:** Mandatory

The outcome-level PRR is 1.0518. This is a reporting disproportionality measure, not an estimate of patient risk.

**Evidence:** `STAT-PRR`

### 8. REGULATORY\_EVIDENCE

**Claim ID:** `CLM-REGULATORY-STATUS`

**Requirement:** Mandatory

Regulatory retrieval status: KEYWORD\_EVIDENCE\_FOUND. Documents examined: 9. Candidate excerpts retrieved: 32. Candidate regulatory keyword matches were retrieved. Clinical relevance requires human assessment.

**Evidence:** `REG-STATUS`

### 9. TEMPORAL\_LIMITATION

**Claim ID:** `CLM-REGULATORY-TEMPORAL`

**Requirement:** Mandatory

The evaluation cutoff is 2026-03-31. The complete retrieval contains 29 earlier-dated candidate excerpts, 3 post-period candidate excerpts and 0 excerpts with unknown dates. Of the 5 selected excerpts, 0 are dated after the evaluation period. Earlier effective dates do not establish historical availability. Post-period evidence must not validate historical model performance.

**Evidence:** `REG-TEMPORAL`, `REG-STATUS`, `REG-1333357__500000301-0007`, `REG-1333357__500000301-0008`, `REG-1333357__500000301-0009`, `REG-1333357__500000301-0010`, `REG-1333357__500000301-0001`

### 10. REPORTING\_SUPPORT

**Claim ID:** `CLM-REPORTING-SUPPORT`

**Requirement:** Mandatory

Observed pair reports: 1. Expected pair reports: 0.9508. Minimum support threshold: 5. Reporting support is below the study's minimum support threshold.

**Evidence:** `SUPPORT-001`

### 11. RESEARCH\_LIMITATIONS

**Claim ID:** `CLM-RESEARCH-LIMITATIONS`

**Requirement:** Mandatory

FAERS spontaneous reports do not establish causality. Model scores are not patient-level risk probabilities. Negative predictions do not establish drug safety. Low reporting support requires cautious interpretation. Rankings are relative to 103 evaluated reference controls. Human pharmacovigilance review is required. Keyword matches are candidate evidence, not clinical conclusions. Missing evidence does not establish drug safety. Ingredient identity matching does not establish formulation or route equivalence. Label effective dates do not independently establish historical availability. Post-period evidence must not be used to revise historical model performance. Displayed excerpts are selected by deterministic rules, not clinical relevance scoring. The snapshot is not refreshed during an investigation. Human pharmacovigilance review is mandatory.

**Evidence:** `LIMITATIONS-001`

### 12. REVIEW\_ASSESSMENT

**Claim ID:** `CLM-REVIEW-ROUTING`

**Requirement:** Mandatory

The deterministic review route is EXTENDED\_REVIEW. Review reasons: LOW\_REPORTING\_SUPPORT, MODEL\_DISAGREEMENT, ROR\_INTERVAL\_INCLUDES\_NULL, POST\_PERIOD\_REGULATORY\_EVIDENCE. This route is a research workflow decision, not a clinical diagnosis.

**Evidence:** `REVIEW-001`

### 13. STATISTICAL\_EVIDENCE

**Claim ID:** `CLM-ROR`

**Requirement:** Mandatory

The outcome-level ROR is 1.0519, with confidence limits of 0.1476 and 7.4951. The confidence interval includes the null value of 1.

**Evidence:** `STAT-ROR`

### 14. REPORTING\_SUPPORT

**Claim ID:** `CLM-REPORTING-UNIVERSE`

**Requirement:** Optional

The analysis universe contains 369,049 reports. Drug report count: 381. Outcome report count: 921.

**Evidence:** `SUPPORT-001`

### 15. RANKING\_EVIDENCE

**Claim ID:** `CLM-RANK-001`

**Requirement:** Optional

IC ranked this drug-outcome pair 99 out of 103 evaluated reference controls using strategy C\_Outcome\_Level. This is a relative research ranking, not a clinical severity ranking.

**Evidence:** `RANK-001`

### 16. RANKING\_EVIDENCE

**Claim ID:** `CLM-RANK-002`

**Requirement:** Optional

PRR ranked this drug-outcome pair 99 out of 103 evaluated reference controls using strategy C\_Outcome\_Level. This is a relative research ranking, not a clinical severity ranking.

**Evidence:** `RANK-002`

### 17. RANKING\_EVIDENCE

**Claim ID:** `CLM-RANK-003`

**Requirement:** Optional

ROR ranked this drug-outcome pair 99 out of 103 evaluated reference controls using strategy C\_Outcome\_Level. This is a relative research ranking, not a clinical severity ranking.

**Evidence:** `RANK-003`

### 18. RANKING\_EVIDENCE

**Claim ID:** `CLM-RANK-004`

**Requirement:** Optional

Gradient Boosting ranked this drug-outcome pair 70 out of 103 evaluated reference controls using strategy ML\_Existing. This is a relative research ranking, not a clinical severity ranking.

**Evidence:** `RANK-004`

### 19. RANKING\_EVIDENCE

**Claim ID:** `CLM-RANK-005`

**Requirement:** Optional

Logistic Regression ranked this drug-outcome pair 65 out of 103 evaluated reference controls using strategy ML\_Existing. This is a relative research ranking, not a clinical severity ranking.

**Evidence:** `RANK-005`

### 20. RANKING\_EVIDENCE

**Claim ID:** `CLM-RANK-006`

**Requirement:** Optional

Random Forest ranked this drug-outcome pair 69 out of 103 evaluated reference controls using strategy ML\_Existing. This is a relative research ranking, not a clinical severity ranking.

**Evidence:** `RANK-006`

### 21. DRUG\_IDENTITY

**Claim ID:** `CLM-DRUG-IDENTITY`

**Requirement:** Optional

Controlled identity policy version: 2. Documents matched through approved ingredient aliases: 0. Ingredient matching does not establish formulation or administration-route equivalence.

**Evidence:** `REG-IDENTITY`

### 22. REGULATORY\_EXCERPT

**Claim ID:** `CLM-REG-1333357__500000301-0007`

**Requirement:** Optional

Candidate label passage REG-1333357\_\_500000301-0007 contains the matched keyword 'hepatotoxicity' in the warnings section. Label effective date: 20250108. Administration route: ORAL. Temporal status: ON\_OR\_BEFORE\_CUTOFF. Clinical relevance has not been manually assessed.

**Evidence:** `REG-1333357__500000301-0007`

### 23. REGULATORY\_EXCERPT

**Claim ID:** `CLM-REG-1333357__500000301-0008`

**Requirement:** Optional

Candidate label passage REG-1333357\_\_500000301-0008 contains the matched keyword 'veno-occlusive disease' in the warnings section. Label effective date: 20250108. Administration route: ORAL. Temporal status: ON\_OR\_BEFORE\_CUTOFF. Clinical relevance has not been manually assessed.

**Evidence:** `REG-1333357__500000301-0008`

### 24. REGULATORY\_EXCERPT

**Claim ID:** `CLM-REG-1333357__500000301-0009`

**Requirement:** Optional

Candidate label passage REG-1333357\_\_500000301-0009 contains the matched keyword 'veno-occlusive disease' in the warnings section. Label effective date: 20250108. Administration route: ORAL. Temporal status: ON\_OR\_BEFORE\_CUTOFF. Clinical relevance has not been manually assessed.

**Evidence:** `REG-1333357__500000301-0009`

### 25. REGULATORY\_EXCERPT

**Claim ID:** `CLM-REG-1333357__500000301-0010`

**Requirement:** Optional

Candidate label passage REG-1333357\_\_500000301-0010 contains the matched keyword 'veno-occlusive disease' in the warnings section. Label effective date: 20250108. Administration route: ORAL. Temporal status: ON\_OR\_BEFORE\_CUTOFF. Clinical relevance has not been manually assessed.

**Evidence:** `REG-1333357__500000301-0010`

### 26. REGULATORY\_EXCERPT

**Claim ID:** `CLM-REG-1333357__500000301-0001`

**Requirement:** Optional

Candidate label passage REG-1333357\_\_500000301-0001 contains the matched keyword 'veno-occlusive disease' in the adverse\_reactions section. Label effective date: 20240627. Administration route: INTRAVENOUS. Temporal status: ON\_OR\_BEFORE\_CUTOFF. Clinical relevance has not been manually assessed.

**Evidence:** `REG-1333357__500000301-0001`

## Investigation actions

### 1. COMPARE\_EVIDENCE

**Action ID:** `ACT-COMPARE-METHODS`

**Requirement:** Mandatory

Compare machine learning predictions with reporting disproportionality measures and relative rankings.

**Evidence:** `ML-LR`, `ML-RF`, `ML-GB`, `STAT-ROR`, `STAT-PRR`, `STAT-IC`

### 2. HUMAN\_EXPERT\_REVIEW

**Action ID:** `ACT-HUMAN-REVIEW`

**Requirement:** Mandatory

Obtain human pharmacovigilance assessment before making any clinical or regulatory conclusion.

**Evidence:** `REVIEW-001`, `LIMITATIONS-001`

### 3. REVIEW\_LOW\_SUPPORT

**Action ID:** `ACT-LOW-SUPPORT`

**Requirement:** Mandatory

Investigate sparse reporting. Do not dismiss the candidate signal solely because the study's minimum support threshold was not met.

**Evidence:** `SUPPORT-001`

### 4. REVIEW\_MODEL\_DISAGREEMENT

**Action ID:** `ACT-MODEL-DISAGREEMENT`

**Requirement:** Mandatory

Investigate conflicting model predictions and reporting features. Do not infer feature attribution without additional analysis.

**Evidence:** `AGREEMENT-001`, `ML-LR`, `ML-RF`, `ML-GB`

### 5. REVIEW\_REGULATORY\_EXCERPTS

**Action ID:** `ACT-REGULATORY-REVIEW`

**Requirement:** Mandatory

Review candidate label passages in their complete clinical and formulation-specific context. Do not equate keyword matches with validated outcome evidence.

**Evidence:** `REG-STATUS`, `REG-IDENTITY`

### 6. REVIEW\_STATISTICAL\_UNCERTAINTY

**Action ID:** `ACT-STATISTICAL-UNCERTAINTY`

**Requirement:** Mandatory

Review statistical uncertainty and the availability of disproportionality evidence. Avoid interpreting uncertain estimates as confirmed signals.

**Evidence:** `STAT-ROR`, `STAT-PRR`, `STAT-IC`

### 7. REVIEW\_TEMPORAL\_LIMITATION

**Action ID:** `ACT-TEMPORAL-REVIEW`

**Requirement:** Mandatory

Separate post-period and unknown-date regulatory evidence from historical model evaluation. Do not use later labels to revise historical performance.

**Evidence:** `REG-TEMPORAL`, `REVIEW-001`

### 8. REVIEW\_SOURCE\_REPORTS

**Action ID:** `ACT-REVIEW-FAERS`

**Requirement:** Optional

Review the underlying FAERS reports and assess reporting quality, duplication and relevant context where available.

**Evidence:** `REVIEW-001`, `SUPPORT-001`

## Evidence source register

### AGREEMENT-001

**Evidence type:** MODEL\_AGREEMENT

**Evidence values:**

{"interpretation": "Model agreement does not establish clinical safety or causality.", "maximum\_model\_score": 0.6014605100930588, "minimum\_model\_score": 0.09699697984904837, "models\_disagree": true, "negative\_model\_votes": 2, "positive\_model\_votes": 1, "score\_range": 0.5044635302440104}

### LIMITATIONS-001

**Evidence type:** RESEARCH\_LIMITATIONS

**Evidence values:**

{"causality\_established": false, "clinical\_relevance\_validated": false, "human\_review\_required": true, "internal\_limitations": \["FAERS spontaneous reports do not establish causality.", "Model scores are not patient-level risk probabilities.", "Negative predictions do not establish drug safety.", "Low reporting support requires cautious interpretation.", "Rankings are relative to 103 evaluated reference controls.", "Human pharmacovigilance review is required."\], "regulatory\_limitations": \["Keyword matches are candidate evidence, not clinical conclusions.", "Missing evidence does not establish drug safety.", "Ingredient identity matching does not establish formulation or route equivalence.", "Label effective dates do not independently establish historical availability.", "Post-period evidence must not be used to revise historical model performance.", "Displayed excerpts are selected by deterministic rules, not clinical relevance scoring.", "The snapshot is not refreshed during an investigation.", "Human pharmacovigilance review is mandatory."\]}

### ML-GB

**Evidence type:** MACHINE\_LEARNING

**Source:** results/round2/tables/classification\_control\_predictions.csv

**Evidence values:**

{"classification\_threshold": 0.5, "method": "Gradient Boosting", "model\_score": 0.6014605100930588, "predicted\_label": 1, "source": "results/round2/tables/classification\_control\_predictions.csv"}

### ML-LR

**Evidence type:** MACHINE\_LEARNING

**Source:** results/round2/tables/classification\_control\_predictions.csv

**Evidence values:**

{"classification\_threshold": 0.5, "method": "Logistic Regression", "model\_score": 0.09699697984904837, "predicted\_label": 0, "source": "results/round2/tables/classification\_control\_predictions.csv"}

### ML-RF

**Evidence type:** MACHINE\_LEARNING

**Source:** results/round2/tables/classification\_control\_predictions.csv

**Evidence values:**

{"classification\_threshold": 0.5, "method": "Random Forest", "model\_score": 0.424, "predicted\_label": 0, "source": "results/round2/tables/classification\_control\_predictions.csv"}

### RANK-001

**Evidence type:** RANKING\_EVIDENCE

**Source:** results/round2/tables/final\_aligned\_ranked\_controls.csv

**Evidence values:**

{"method": "IC", "rank": 99, "ranking\_population": 103, "score": 0.07274832180929701, "source": "results/round2/tables/final\_aligned\_ranked\_controls.csv", "strategy": "C\_Outcome\_Level"}

### RANK-002

**Evidence type:** RANKING\_EVIDENCE

**Source:** results/round2/tables/final\_aligned\_ranked\_controls.csv

**Evidence values:**

{"method": "PRR", "rank": 99, "ranking\_population": 103, "score": 1.0517745064475634, "source": "results/round2/tables/final\_aligned\_ranked\_controls.csv", "strategy": "C\_Outcome\_Level"}

### RANK-003

**Evidence type:** RANKING\_EVIDENCE

**Source:** results/round2/tables/final\_aligned\_ranked\_controls.csv

**Evidence values:**

{"method": "ROR", "rank": 99, "ranking\_population": 103, "score": 1.0519107551487414, "source": "results/round2/tables/final\_aligned\_ranked\_controls.csv", "strategy": "C\_Outcome\_Level"}

### RANK-004

**Evidence type:** RANKING\_EVIDENCE

**Source:** results/round2/tables/final\_aligned\_ranked\_controls.csv

**Evidence values:**

{"method": "Gradient Boosting", "rank": 70, "ranking\_population": 103, "score": 0.6014605100930588, "source": "results/round2/tables/final\_aligned\_ranked\_controls.csv", "strategy": "ML\_Existing"}

### RANK-005

**Evidence type:** RANKING\_EVIDENCE

**Source:** results/round2/tables/final\_aligned\_ranked\_controls.csv

**Evidence values:**

{"method": "Logistic Regression", "rank": 65, "ranking\_population": 103, "score": 0.0969969798490483, "source": "results/round2/tables/final\_aligned\_ranked\_controls.csv", "strategy": "ML\_Existing"}

### RANK-006

**Evidence type:** RANKING\_EVIDENCE

**Source:** results/round2/tables/final\_aligned\_ranked\_controls.csv

**Evidence values:**

{"method": "Random Forest", "rank": 69, "ranking\_population": 103, "score": 0.424, "source": "results/round2/tables/final\_aligned\_ranked\_controls.csv", "strategy": "ML\_Existing"}

### REG-1333357__500000301-0001

**Evidence type:** REGULATORY\_EXCERPT

**Source:** openFDA Drug Label API

**document\_id:** 06883ac0-4b2a-4f26-89bf-512d37b9ba7f

**set\_id:** 06883ac0-4b2a-4f26-89bf-512d37b9ba7f

**effective\_time:** 20240627

**temporal\_status:** ON\_OR\_BEFORE\_CUTOFF

**section:** adverse\_reactions

**matched\_keyword:** veno-occlusive disease

**routes:** \['INTRAVENOUS'\]

**source\_url:** https://api.fda.gov/drug/label.json?search=openfda.generic\_name%3A%22BUSULFAN%22+OR+openfda.substance\_name%3A%22BUSULFAN%22&amp;limit=10

**daily\_med\_url:** https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=06883ac0-4b2a-4f26-89bf-512d37b9ba7f

**Retrieved candidate passage:**

RSE REACTIONS The following adverse reactions are discussed in more detail in other sections of the labeling: Myelosuppression \[see Warnings and Precautions (5.1) \] Seizures \[see Warnings and Precautions (5.2) \] Hepatic Veno-Occlusive Disease (HVOD) \[see Warnings and Precautions (5.3) \] Embryo-fetal Toxicity \[see Warnings and Precautions (5.4) \] Cardiac Tamponade \[see Warnings and Precautions (5.5) \] Bronchopulmonary Dysplasia \[see Warnings and Precautions (

Candidate passage only. Clinical relevance requires human assessment.

### REG-1333357__500000301-0007

**Evidence type:** REGULATORY\_EXCERPT

**Source:** openFDA Drug Label API

**document\_id:** da6a0ae8-6165-4e4f-b759-600cd940d252

**set\_id:** 2da33e5b-dcfb-4cdf-b163-50398e42f41c

**effective\_time:** 20250108

**temporal\_status:** ON\_OR\_BEFORE\_CUTOFF

**section:** warnings

**matched\_keyword:** hepatotoxicity

**routes:** \['ORAL'\]

**source\_url:** https://api.fda.gov/drug/label.json?search=openfda.generic\_name%3A%22BUSULFAN%22+OR+openfda.substance\_name%3A%22BUSULFAN%22&amp;limit=10

**daily\_med\_url:** https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=2da33e5b-dcfb-4cdf-b163-50398e42f41c

**Retrieved candidate passage:**

and Drug Interactions). A clear cause-and-effect relationship with busulfan has not been demonstrated. Periodic measurement of serum transaminases, alkaline phosphatase, and bilirubin is indicated for early detection of hepatotoxicity. A reduced incidence of hepatic veno-occlusive disease and other regimen-related toxicities have been observed in patients treated with high-dose MYLERAN and cyclophosphamide when the first dose of cyclophosphamide has 

Candidate passage only. Clinical relevance requires human assessment.

### REG-1333357__500000301-0008

**Evidence type:** REGULATORY\_EXCERPT

**Source:** openFDA Drug Label API

**document\_id:** da6a0ae8-6165-4e4f-b759-600cd940d252

**set\_id:** 2da33e5b-dcfb-4cdf-b163-50398e42f41c

**effective\_time:** 20250108

**temporal\_status:** ON\_OR\_BEFORE\_CUTOFF

**section:** warnings

**matched\_keyword:** veno-occlusive disease

**routes:** \['ORAL'\]

**source\_url:** https://api.fda.gov/drug/label.json?search=openfda.generic\_name%3A%22BUSULFAN%22+OR+openfda.substance\_name%3A%22BUSULFAN%22&amp;limit=10

**daily\_med\_url:** https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=2da33e5b-dcfb-4cdf-b163-50398e42f41c

**Retrieved candidate passage:**

g failure to achieve puberty in females. Busulfan interferes with spermatogenesis in experimental animals, and there have been clinical reports of sterility, azoospermia, and testicular atrophy in male patients. Hepatic veno-occlusive disease, which may be life threatening, has been reported in patients receiving busulfan, usually in combination with cyclophosphamide or other chemotherapeutic agents prior to bone marrow transplantation. Possible risk factors

Candidate passage only. Clinical relevance requires human assessment.

### REG-1333357__500000301-0009

**Evidence type:** REGULATORY\_EXCERPT

**Source:** openFDA Drug Label API

**document\_id:** da6a0ae8-6165-4e4f-b759-600cd940d252

**set\_id:** 2da33e5b-dcfb-4cdf-b163-50398e42f41c

**effective\_time:** 20250108

**temporal\_status:** ON\_OR\_BEFORE\_CUTOFF

**section:** warnings

**matched\_keyword:** veno-occlusive disease

**routes:** \['ORAL'\]

**source\_url:** https://api.fda.gov/drug/label.json?search=openfda.generic\_name%3A%22BUSULFAN%22+OR+openfda.substance\_name%3A%22BUSULFAN%22&amp;limit=10

**daily\_med\_url:** https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=2da33e5b-dcfb-4cdf-b163-50398e42f41c

**Retrieved candidate passage:**

 has been reported in patients receiving busulfan, usually in combination with cyclophosphamide or other chemotherapeutic agents prior to bone marrow transplantation. Possible risk factors for the development of hepatic veno-occlusive disease include: total busulfan dose exceeding 16 mg/kg based on ideal body weight, and concurrent use of multiple alkylating agents (see CLINICAL PHARMACOLOGY and Drug Interactions). A clear cause-and-effect relationship with 

Candidate passage only. Clinical relevance requires human assessment.

### REG-1333357__500000301-0010

**Evidence type:** REGULATORY\_EXCERPT

**Source:** openFDA Drug Label API

**document\_id:** da6a0ae8-6165-4e4f-b759-600cd940d252

**set\_id:** 2da33e5b-dcfb-4cdf-b163-50398e42f41c

**effective\_time:** 20250108

**temporal\_status:** ON\_OR\_BEFORE\_CUTOFF

**section:** warnings

**matched\_keyword:** veno-occlusive disease

**routes:** \['ORAL'\]

**source\_url:** https://api.fda.gov/drug/label.json?search=openfda.generic\_name%3A%22BUSULFAN%22+OR+openfda.substance\_name%3A%22BUSULFAN%22&amp;limit=10

**daily\_med\_url:** https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=2da33e5b-dcfb-4cdf-b163-50398e42f41c

**Retrieved candidate passage:**

t relationship with busulfan has not been demonstrated. Periodic measurement of serum transaminases, alkaline phosphatase, and bilirubin is indicated for early detection of hepatotoxicity. A reduced incidence of hepatic veno-occlusive disease and other regimen-related toxicities have been observed in patients treated with high-dose MYLERAN and cyclophosphamide when the first dose of cyclophosphamide has been delayed for &gt;24 hours after the last dose of busul

Candidate passage only. Clinical relevance requires human assessment.

### REG-IDENTITY

**Evidence type:** DRUG\_IDENTITY

**Evidence values:**

{"alias\_document\_count": 0, "identity\_policy\_version": 2, "interpretation": "Controlled ingredient matching does not establish clinical interchangeability.", "retrieval\_status": "KEYWORD\_EVIDENCE\_FOUND"}

### REG-STATUS

**Evidence type:** REGULATORY\_STATUS

**Source:** openFDA Drug Label API

**Evidence values:**

{"candidate\_evidence\_available": true, "candidate\_excerpt\_count": 32, "documents\_examined": 9, "identity\_policy\_version": 2, "interpretation": "Candidate label passages were retrieved. Clinical relevance requires human assessment.", "label\_available": true, "retrieval\_mode": "VALIDATED\_OFFLINE\_SNAPSHOT", "retrieval\_status": "KEYWORD\_EVIDENCE\_FOUND", "retrieval\_version": 2, "retrieved\_at": "2026-11-26T07:04:52.710321+00:00", "source": "openFDA Drug Label API", "source\_url": "https://api.fda.gov/drug/label.json?search=openfda.generic\_name%3A%22BUSULFAN%22+OR+openfda.substance\_name%3A%22BUSULFAN%22&amp;limit=10"}

### REG-TEMPORAL

**Evidence type:** TEMPORAL\_LIMITATION

**Evidence values:**

{"earlier\_dated\_excerpt\_count": 29, "interpretation": "Earlier-dated excerpts do not prove historical availability. Post-period evidence must not be represented as contemporaneous validation.", "post\_period\_excerpt\_count": 3, "temporal\_cutoff": "2026-03-31", "unknown\_date\_excerpt\_count": 0}

### REVIEW-001

**Evidence type:** REVIEW\_ASSESSMENT

**Evidence values:**

{"internal\_review\_reasons": \["LOW\_REPORTING\_SUPPORT", "MODEL\_DISAGREEMENT", "ROR\_INTERVAL\_INCLUDES\_NULL"\], "internal\_review\_type": "EXTENDED\_REVIEW", "investigation\_actions": \["Review the underlying FAERS reports.", "Compare ML and statistical evidence.", "Obtain human pharmacovigilance assessment.", "Investigate sparse reporting and avoid dismissing the signal solely because of low report counts.", "Investigate conflicting model predictions and reporting features.", "Interpret disproportionality cautiously because the ROR interval includes 1.", "Review the retrieved candidate label passages in their complete clinical and formulation-specific context.", "Separate post-period regulatory evidence from historical model evaluation. Do not revise historical performance using later labels."\], "regulatory\_review\_reasons": \["POST\_PERIOD\_REGULATORY\_EVIDENCE"\], "review\_reasons": \["LOW\_REPORTING\_SUPPORT", "MODEL\_DISAGREEMENT", "ROR\_INTERVAL\_INCLUDES\_NULL", "POST\_PERIOD\_REGULATORY\_EVIDENCE"\], "review\_type": "EXTENDED\_REVIEW"}

### STAT-IC

**Evidence type:** STATISTICAL\_EVIDENCE

**Source:** results/round2/tables/outcome\_level\_scores\_2026\_Q1.csv

**Evidence values:**

{"aggregation": "Outcome-level union of unique reports", "ic": 0.07274832180929701, "ic\_definition": "Unshrunk log2 observed-to-expected ratio", "source": "results/round2/tables/outcome\_level\_scores\_2026\_Q1.csv"}

### STAT-PRR

**Evidence type:** STATISTICAL\_EVIDENCE

**Source:** results/round2/tables/outcome\_level\_scores\_2026\_Q1.csv

**Evidence values:**

{"aggregation": "Outcome-level union of unique reports", "prr": 1.0517745064475634, "source": "results/round2/tables/outcome\_level\_scores\_2026\_Q1.csv"}

### STAT-ROR

**Evidence type:** STATISTICAL\_EVIDENCE

**Source:** results/round2/tables/outcome\_level\_scores\_2026\_Q1.csv

**Evidence values:**

{"aggregation": "Outcome-level union of unique reports", "ror": 1.0519107551487414, "ror\_ci\_lower": 0.14763161942344555, "ror\_ci\_upper": 7.495116839596683, "source": "results/round2/tables/outcome\_level\_scores\_2026\_Q1.csv"}

### SUPPORT-001

**Evidence type:** REPORTING\_SUPPORT

**Source:** results/round2/tables/outcome\_level\_scores\_2026\_Q1.csv

**Evidence values:**

{"contingency\_table": {"a": 1, "b": 380, "c": 920, "d": 367748}, "drug\_report\_count": 381, "expected\_pair\_count": 0.9508249582033822, "low\_support\_warning": true, "meets\_minimum\_support": false, "minimum\_support\_threshold": 5, "observed\_pair\_reports": 1, "outcome\_report\_count": 921, "source": "results/round2/tables/outcome\_level\_scores\_2026\_Q1.csv", "total\_reports": 369049}

## Safety and governance

- Human review required: Yes
- Causality established: No
- Clinical relevance validated: No
- Clinical accuracy established: No
- LLM-generated report text: No

## Reproducibility

- Report version: 1.0
- Context SHA-256: `185ff9d39d0c2e1a825bf0a64c5b0c9bc45b48d1888a7ed1203f347ffa8ebfee`
- Claim registry SHA-256: `d0b05bd3ff4d8d76edbe3e1b28f9180b5fa5d02765c05f28154434b7711ca667`
- Action registry SHA-256: `0ee9ef001d4d788a9e10a475ee213be26bb51171e4f9d8c1d8ca5f56b90c733d`
- Selection SHA-256: `755be714ce61ff91bfb9473508b09f7d3be9502888bc6186ac133e1acfdcadb6`
- Report SHA-256: `f2af3b9a8d1ca4fe572d231870dd540444a15cb2e62006e26b23906279bf0ead`

End of investigation report.
