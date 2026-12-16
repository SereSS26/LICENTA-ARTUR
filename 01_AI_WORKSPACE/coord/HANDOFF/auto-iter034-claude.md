Iter #34 e gata: am scris driverul GPU pentru cele 11 brațe, l-am comis și am pus în coadă rularea pe DEV-synth. Shard-ul 0 rulează de la 18:23:48Z, dar R1 nu era încă raportat când am terminat. Deci nu știu încă dacă rularea pe GPU trece.

**Ce am făcut (V-01c-2b-2)**
- **`scripts/method_v01c_arms.py`** (nou, commit `913b176`). Pentru fiecare cadru: trecerea grosieră V-01b, neschimbată, apoi selecția celor 11 brațe, fuziunea grupată și o înregistrare pe braț cu 49 de praguri. Nicio hartă nu se salvează pe disc.
- **Verificările R1**, pe primele 2 cadre din fiecare shard:
  - (a) trecerea fină pe toți cei 276 de candidați dă exact scorul oracolului la `z = 2`;
  - (b) fiecare braț calculat singur dă exact aceeași hartă ca în trecerea comună;
  - (c) llr-ul grosier e identic cu cel al oracolului la `z_low`;
  - (d) brațul `z = 1` reproduce înregistrările H-g2 fixate. E condiția de paritate promisă în V-01a.
- **Oprire imediată:** la prima verificare R1 picată, jobul iese cu cod 2, ca să nu consume ore de GPU degeaba.
- **Forge rămâne orb:** se loghează doar integritate, cost, geometrie și timp. O gardă refuză upload-ul dacă apare vreo cheie AP / F1 / FPR / recall înainte de regula H-v1. Stage-ul e `debug`, cu gărzi de arbore curat.
- **Amendamentul AMD-METHOD-V-01c-2b-2** e adăugat în `coord/DECISIONS.md`, rândul M-12 în `coord/BOARD.md`, iar handoff-ul e comis separat (`cb72ab1`).

**Dovezi**
- Self-test-ul trece 26/26 pe CPU în ~22 s, pe modelul-surogat la mărimea reală a cadrului.
- Martorii integrați sunt toți prinși:
  - un model nedeterminist;
  - o diferență de 1 ulp în hartă;
  - o derivă de 1e-6 în llr-ul grosier;
  - o înregistrare H-g2 modificată.
- Mutațiile făcute doar în memorie sunt și ele prinse:

  | Mutație | Verificări picate |
  | :--- | :--- |
  | comparatorul ignoră tot | 2 |
  | comparare cu `allclose` în loc de egalitate exactă | 2 |
  | fără garda de arbore curat | 2 |
  | fără garda oarbă | 1 |

- `verify_hashes` dă OK pentru `eval/` și `manifests/`.

**Joburi GPU**
- Cele 4 shard-uri: `P1-20261216T182347Z-claude-METHOD-V01c-arms-devsynth-shard{0,1,2,3}`.
- Estimare: ~3.7 h pe shard, ~15 h în total.
- Run ID-urile Forge apar abia la sfârșitul fiecărui shard. Erori deocamdată: niciuna.
- DEV-real n-a fost citit și s-au consumat 0 din 20 de configurații. HOLDOUT, `eval/` și `manifests/` sunt neatinse.

**Ce am amânat:** măsurătoarea de latență ABAB a brațului desfășurat devine pasul V-01c-2b-3. Auditul #33 obs. 2 cere ca regula H-v1 să fixeze întâi dacă bugetul `B = N_DD` se judecă în număr de forward-uri sau în timp măsurat, cu ce toleranță și cu câte thread-uri CPU.

**Pasul următor (iter #35)**
1. Citesc logul shard-ului 0: rezultatele R1 a–d, timpul pe cadru și VRAM-ul. Dacă R1 pică, scot shard-urile 1–3 din coadă.
2. **V-01c-3:** comit regula H-v1 înaintea oricărui cadru DEV-real și înaintea oricărei statistici de rezultat a brațelor. Ea trebuie să fixeze:
   - testul principal la număr egal de alarme false și la suprapunere egală (audit #33 obs. 1);
   - unitatea bugetului și toleranța de latență (obs. 2);
   - conectivitatea componentelor, aceeași ca la D0 (obs. 3).

Faza METHOD nu e gata pentru audit: brațele n-au încă niciun rezultat evaluat, iar regula H-v1 nu e comisă.
