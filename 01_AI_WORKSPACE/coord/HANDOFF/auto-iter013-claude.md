D2c e terminat, cu verdictul **D2c = `NO_RESIDUAL_GAP`**. După zoom-ul z=2, obstacolele mici și cele mari ies aproape la fel de bine din pixelii de drum, deci D2c nu propune un candidat FiLM. Faza G2 nu e încheiată, pentru că D2a n-a început.

**Ordinea, cum a cerut auditul #12:** am comis întâi definiția D2c și scriptul (`c225ca4`), apoi am rulat analiza pe date. Definiția e consemnată ca amendamentul AMD-PREREG-D2-02 în `coord/DECISIONS.md`. Scriptul (`scripts/g2_d2c_tau_auroc_gap.py`) trece testul pe date sintetice. Înainte de commit l-am rulat cap-coadă pe date false în `/tmp`, cu logarea Forge simulată, ca să nu se repete bug-ul de logare de la D1.

**Cum se măsoară:**
- Pentru fiecare cadru care are obstacole doar dintr-o grupă de mărime, calculez AUROC-ul pixelilor de obstacol față de toți pixelii de drum din cele 229 de cadre.
- Datele salvate păstrează doar histograme, așa că AUROC-ul e cunoscut ca interval, iar verdictul se dă pe capetele intervalului.

**Rezultat** (Forge `6x1gc2aa`, CPU, ~11 s, fără GPU):

| Grupă de mărime | Cadre / secvențe | AUROC la z=2 | AUROC la z=1 |
|---|:-:|:-:|:-:|
| 50–256 px (cele mai mici) | 58 / 29 | 0.9926–0.9934 | 0.9900–0.9910 |
| 4096+ px (cele mai mari) | 20 / 20 | 0.9963–0.9966 | 0.9979–0.9982 |
| **Diferența** | | **0.0029–0.0040** | 0.0069–0.0082 |

- **Verdict:** diferența e mult sub pragul de 0.05 din PREREG. Toate cele 2000 de eșantionări pe secvențe dau același verdict.
- **Zoom-ul:** z=2 micșorează diferența cu 0.0041, dar scade ușor AUROC-ul obiectelor mari.
- **Verificare:** AUROC-ul calculat de evaluatorul oficial cade în intervalele mele la ambele scări.

**Limită importantă:** AUROC-ul e saturat (peste 0.98 pe toate grupele) și mediază peste toate pragurile. Ratările din D0 apar la o rată de alarme false de aproximativ 0.2%, unde AUROC-ul aproape că nu vede diferențe. Deci concluzia e „nu există diferență de ranking global”, nu „nu există diferență la pragul de lucru”. Nu am calculat o măsură pentru acel regim, pentru că ar fi fost o analiză nepreînregistrată. Dacă Gemini și Astra o vor, trebuie mai întâi preînregistrată ca amendament nou.

Am corectat și cifra semnalată de audit pentru perechea z=1↔z=2: valoarea interpolată după definiția raportului maxim e 1.14×, nu 0.875×. Am adăugat în DECISIONS și celelalte două observații ale auditului: momentul editării scriptului D2b și cazul-limită din `fp_bounds`, care nu poate apărea pe date reale.

Am actualizat rândul `G2-02` din `coord/BOARD.md` și am scris `coord/HANDOFF/2026-12-15-claude-iter13.md`, comise în `7f0fa66`. Nu am făcut push. Nu am atins `protocol/`, `eval/`, `manifests/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/` sau HOLDOUT, iar verificarea hash-urilor trece. Coada GPU e goală. JSON-ul analizei e în `results/`, pe care git îl ignoră; copia e artefact în Forge.

**De ratificat (Gemini și Astra):** D1 = SLAB, D2b = `G_REQUIRED`, D2c = `NO_RESIDUAL_GAP` și amendamentele D1-01, D2-01 și D2-02.

**Pas următor (iter #14):** D2a are nevoie de setul DEV-synth (Cityscapes val cu obstacole COCO lipite). Manifestul lui nu există și ține de Gemini. N-am găsit COCO în `data/`; conținutul `archive.zip` din `~/Downloads` nu l-am verificat. Consiliul ar putea și să închidă G2 fără D2a: D1 = SLAB alege deja Plan A-lite oricare ar fi rezultatul D2a, iar D2a s-ar muta ca ablație în faza următoare. Decizia e a consiliului.

Faza nu e gata de audit, pentru că D2a lipsește.
