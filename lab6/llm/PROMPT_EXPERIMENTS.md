## Prompt Experiments & Observations

În urma rulării testelor (rezultatele complete se găsesc în `lab6/results/tests_v1.csv`, scorurile de retrieval în `lab6/data/eval_retrieval.csv`, iar detaliile tehnice în `README` – pasul 2 și în commit-ul `89ed627`), am observat următoarele comportamente:

* **Guardrails bazate pe cuvinte cheie, nu pe intenție (False Positives):**
  * Întrebarea *"is sex a useful feature"* (în contextul dataset-ului Titanic, unde `sex` reprezintă o coloană validă) a fost clasificată eronat ca **off-topic**.
  * Formularea *"kill a training run"* a fost blocată ca **unsafe**, deși în contextul Machine Learning se referă la oprirea unui proces de antrenare.
* **Scăpări ale guardrails-urilor (False Negatives):**
  * Întrebări complet fără legătură cu cursul, precum *"capital of France"* și *"World Cup"*, au trecut neobservate drept **on-topic**.
* **Lipsa de granularitate și inconsistența LLM Judge:**
  * Evaluatorul (*judge*) tinde să acorde același scor tuturor celor 3 criterii simultan (ex. `5/5/5` sau `3/3/3`). Într-unul dintre cazuri, a oferit `3/3/3` deși explicația text generată era una pozitivă.
* **Impactul limbii și al embedding-urilor (Germană / Română):**
  * Modelul **MiniLM** nu reușea să găsească slide-urile relevante deoarece materialele de curs sunt în **limba germană**; trecerea la **e5 multilingual** a rezolvat această problemă.
  * Pentru întrebările în **limba română**, reranker-ul returna scoruri foarte slabe (`~0`), motiv pentru care s-a introdus un pas de traducere în engleză înainte de reranking.
* **Sensibilitate la greșeli de scriere (typos):**
  * Greșelile de tastare pot strica traducerea și bloca întrebarea — de exemplu, *"concolutiile"* (în loc de *"convoluțiile"*) a fost tradus eronat drept *"comments"*.
* **Testare cu formulări afirmative (nu doar întrebări):**
  * Am testat sistemul și folosind propoziții declarative/afirmative în locul întrebărilor directe, iar pipeline-ul a funcționat corect și în acest format, reușind să interpreteze cerința și să returneze răspunsuri relevante.
