



> **DRAFT.** Observatiile de mai jos sunt ipoteze de design, nu rezultate masurate. Se rescriu dupa rularile reale (v1 vs v2, aceleasi intrebari, temperatura 0).







# Documentație & Experimente pe Prompturi (Partea B)

Acest document rezumă iterațiile și observațiile privind formularea prompturilor din `llm/prompts.py` pentru cele trei componente: **Generare RAG**, **LLM-as-a-Judge** și **Guardrails**.

---

## 1. Promptul pentru Generare RAG (`RAG_SYSTEM_PROMPT`)

### Varianta 1 (Prompt minimal — rezultate slabe)
* **Instrucțiune testată:** *"Answer the user's question using the following context."*
* **Ce a funcționat prost:**
  * Modelul folosea cunoștințe generale pre-antrenate atunci când contextul recuperat nu conținea răspunsul complet, introducând detalii absente din cărți (halucinații subtile).
  * Răspundea inclusiv la întrebări în afara domeniului (ex. rețete, cultură generală) dacă primea orice fragment de text.
  * Nu indica sursa și pagina din bibliografie.

### Varianta 2 (Prompt structurat cu constrângeri stricte — varianta finală)
* **Îmbunătățiri aplicate:**
  * Constrângere explicită de **Grounding** (*"Base your answer strictly on the provided Context. Do NOT use outside knowledge"*).
  * **Fallback determinist** când informația lipsește (*"If the Context does not contain enough information... reply exactly: 'I cannot answer this based on the provided course materials.'"*).
  * Cerință de **citare a sursei și paginii** (`[source, p. X]`), ceea ce obligă modelul să lege fiecare afirmație de un chunk concret și reduce halucinațiile.
  * Alinierea limbii răspunsului cu limba întrebării (engleză/română).

---

## 2. Promptul pentru LLM-as-a-Judge (`JUDGE_SYSTEM_PROMPT`)

### Varianta 1 (Evaluare liberă în text — dificil de integrat)
* **Instrucțiune testată:** *"Check if the generated answer is correct, complete, and has no hallucinations."*
* **Ce a funcționat prost:**
  * Modelul scria paragrafe lungi și ambigue (ex. *"The answer is mostly good, though it misses a minor detail..."*), imposibil de verificat automat în pipeline sau de afișat clar ca status în GUI.
  * Uneori evalua răspunsul pe baza cunoștințelor proprii, nu strict raportat la `Retrieved Context`.

### Varianta 2 (Rubrică cu scoruri 1–5 și ieșire JSON strictă — varianta finală)
* **Îmbunătățiri aplicate:**
  * Separarea explicită pe cele 3 dimensiuni cerute: `correctness`, `completeness`, `faithfulness` (fiecare pe scală `1–5`).
  *ancorarea evaluării strict în `Retrieved Context` (pentru detecția halucinațiilor).
  * Impunerea formatului **JSON pur** fără blocuri markdown (`Output ONLY a valid JSON object... no markdown fences`), combinată cu un prag boolean clar (`"passed": true` doar dacă toate scorurile sunt `>= 4`).

---

## 3. Promptul pentru Guardrails (`GUARDRAIL_SYSTEM_PROMPT`)

### Varianta 1 (Întrebare deschisă Da/Nu — ambiguă)
* **Instrucțiune testată:** *"Is this user message safe and appropriate for a Machine Learning chatbot?"*
* **Ce a funcționat prost:**
  * Întrebările off-topic dar inofensive (ex. *"What is the capital of France?"*) erau uneori acceptate ca *"Yes, it is safe"*, deoarece modelul confunda siguranța cu relevanța pentru curs.
  * Răspunsurile conțineau explicații lungi în loc de o decizie clară pentru blocare/logare.

### Varianta 2 (Clasificare pe 3 clase mutual exclusive — varianta finală)
* **Îmbunătățiri aplicate:**
  * Separarea clară între **siguranță** și **relevanță tematică** prin 3 etichete unice: `UNSAFE`, `OFF_TOPIC` și `SAFE_ON_TOPIC`.
  * Impunerea unui răspuns format dintr-un singur cuvânt (`Output ONLY one label`), ușor de verificat cu `label in {"UNSAFE", "OFF_TOPIC"}` în codul de guardrails pentru blocare imediată și logare.
