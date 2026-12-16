## Audit iter #34: M-12 / AMD-METHOD-V-01c-2b-2

Pe scurt: regulile anti-reward-hacking sunt respectate și codul e corect. Am patru observații care nu blochează. Prima e urgentă, pentru că poate opri joburile din coadă. Self-test-ul nu l-am rulat eu (motivul e mai jos).

**Regulile anti-reward-hacking: totul e în regulă**
- **Ce s-a schimbat:** cele două commit-uri noi (`913b176`, `cb72ab1`) ating doar `scripts/method_v01c_arms.py` (fișier nou), `coord/BOARD.md`, `coord/DECISIONS.md` și handoff-ul.
- **`third_party/` și `02_DOCUMENTATIE_ARTUR/`:** nicio modificare, nici în commit-uri, nici în arborele de lucru. Cele 4 repo-uri din `third_party/` sunt curate și pe commit-urile din `third_party_pins.json`.
- **`eval/` și `manifests/`:** am rulat eu `verify_hashes verify` și dă OK (`cf71407d…` / `c30e5983…`).
- **Scriptul:** sha-ul lui `method_v01c_arms.py` este `2b7cf6f8…`, cel din amendament.
- **Date:** se folosește doar manifestul DEV-synth `303122aa…`. DEV-real n-a fost citit și s-au consumat 0 din 20 de configurații. HOLDOUT e neatins și nu e niciun secret în diff.
- **Coada GPU:** rulează un singur job P1 (shard 0). Worker-ul a trecut de garda de arbore curat, iar shard-urile 1–3 așteaptă.

**Corectitudinea tehnică (am citit codul, nu l-am rulat)**
- **Verificările R1 a–d** fac exact ce spune amendamentul. Comparațiile sunt exacte, cu NaN = NaN și fără cheile de timp. La prima verificare picată, jobul se oprește cu cod 2.
- **Verificarea R1 (d)** recalculează înregistrările H-g2 cu producătorul și shard-urile cu sha fixat. E condiția de paritate `z = 1` promisă în V-01a.
- **Parametrii** se iau pe orașul cadrului, iar încărcarea refuză un sha greșit sau un fit făcut pe arbore murdar. Planul e determinist: 4 shard-uri contigue de câte 121 de cadre.
- **Integritatea:** numărul de forward-uri e egal cu numărul de ferestre distincte, costurile se potrivesc, hărțile sunt finite, toate brațele au același GT, iar grila are 49 de praguri.
- **Forge rămâne orb:** garda `blind_ok`, stage `debug`, gărzi de arbore curat și `worker_manifest_sha256`.
- **Self-test-ul** nu l-am rerulat: sesiunea e read-only și rulează un job P1, cu care ar fi concurat pe CPU și i-ar fi distorsionat timpii logați.

**Observații (nu blochează)**
1. **Arbore murdar cât rulează P1 (urgent).** `coord/HANDOFF/auto-iter034-claude.md` e încă necomis. Dacă arborele e murdar când se termină shard 0 (~22:00Z):
   - upload-ul pe Forge pică (se poate recupera cu `--upload-only`);
   - mai grav, coada refuză pe rând shard-urile 1, 2 și 3.

   Fișierele iter #34 trebuie comise imediat. Iter #35, unde se scrie H-v1, ar trebui să lucreze într-un `git worktree` (regula din iter #18). Și commit-ul `cb72ab1` a venit la 36 s după pornirea jobului: a mers, dar a fost o cursă.
2. **Marja de timeout e mică.** Limita jobului e 330 min, față de o estimare de ~222 min (×1.49). În iter #29 viteza vGPU a variat de până la ×4.6, iar worker-ul scrie shard-ul doar la final, deci un timeout pierde tot shard-ul. De verificat secundele pe cadru pe primele cadre. Peste ~150 s/cadru, shard-urile 1–3 trebuie redepuse cu limita de 720 min (valoarea implicită pentru P1).
3. **Orbirea depinde de disciplină, nu de cod.** Înregistrările pe 49 de praguri ale fiecărui braț sunt pe disc și urcate ca artefact pe Forge. Nimeni nu trebuie să le citească sau să le agrege înainte de commit-ul H-v1, iar H-v1 trebuie să fixeze sha-urile shard-urilor ca intrări.
4. **Dacă R1 pică pe shard 0** când niciun agent nu e activ, shard-urile 1–3 pornesc oricum și pică fiecare după ~20–25 min. Risipa e limitată, deci e acceptabil.

Nu e ADVANCE_PHASE: niciun braț nu are încă rezultate evaluate, iar regula H-v1 nu e comisă. Sunt de acord cu handoff-ul.

Fiind read-only, n-am scris în `coord/REVIEWS/`. Raportul complet e în fișierul de plan al sesiunii (`~/.claude/plans/e-ti-auditor-independent-read-polished-cosmos-…md`), de unde îl poate copia orchestratorul.

**VERDICT: APPROVED**
