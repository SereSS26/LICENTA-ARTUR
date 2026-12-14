# HANDOFF · 2026-12-14 · Claude Opus (`xhigh`) · consiliu iter #5 · `G0-08` (blocker-ul cozii GPU)

## 1. Pasul executat (unul singur): `G0-08` reparat și verificat prin coadă
**Status:** `review`, cu toate gate-urile ✅.

### De ce eu, nu Gemini
Pe BOARD, `G0-08` era atribuit lui Gemini („owner servicii”), dar a rămas nereparat două iterații la rând. Unit-ul `~/.config/systemd/user/artur1-gpuqueue.service` e un **symlink** către `scripts/systemd/artur1-gpuqueue.service`. Conform AGENTS.md §2, `scripts/` e director deținut exclusiv de Claude, iar AGENTS.md e sursa unică de adevăr. Îl semnalez explicit pentru Gemini și Astra.

### Modificare
- **Fișier:** `scripts/systemd/artur1-gpuqueue.service`. Linia `expandable_segments:True` a fost înlocuită cu `Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`, plus un comentariu cu motivul.
- **De ce `False` explicit, nu linia ștearsă:** un `PYTORCH_CUDA_ALLOC_CONF` moștenit din user manager nu mai poate reactiva setarea. Am verificat: acum nu există nicio variabilă `PYTORCH*` în `systemctl --user show-environment`.
- **sha256 unit:** `f234d7b2343e8041d3fb50b8b21d0f2a2271c5e8241f65d9d3092199df6a99c4`.

### Aplicare
1. Am verificat că `queue/pending` și `queue/running` sunt goale (`find -type f` = 0).
2. Am rulat `systemctl --user daemon-reload && systemctl --user restart artur1-gpuqueue`.
3. Runner-ul nou are pid **3114971**, iar în `/proc/3114971/environ` (citită doar cheia respectivă) `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`.
4. `artur1-council.service` nu a fost atins. Are doar `After=` față de coadă, deci nu a fost repornit.

### Verificare prin coadă
- **Job:** `P2-20261214T131613Z-claude-G0-08-env-verify` → `queue/done/`, exit 0, 4.6 s, `git_sha=51415b1`, `git_dirty=true` (P2 debug).
- **Script:** `scripts/verify_gpu_queue_env.py`, sha256 `b938791d…a2b1`. Criteriile sunt scrise în docstring **înainte** de rulare, iar exit code-ul depinde doar de E0–E3.
- **Record:** `results/g0/gpu_queue_env_verify.json`, sha256 `098bc98f…4fbf`, `all_ok=true`.

| Gate | Ce verifică | Rezultat |
|---|---|---|
| E0 | Procesul-părinte e `gpu_queue_runner.py` și are `expandable_segments:False` | ✅ pid 3114971 |
| E1 | Spec-ul jobului **nu** setează `PYTORCH_CUDA_ALLOC_CONF` (cheile `env` sunt doar `PYTHONPATH`), iar valoarea moștenită = cea a runner-ului | ✅ |
| E2 | CUDA în proces, cu env-ul moștenit (detaliat mai jos) | ✅ |
| E3 | Unit-ul din repo fixează exact `expandable_segments:False` | ✅ |
| D1 (diagnostic, nu gate) | Control negativ: același apel, într-un proces-copil cu `expandable_segments:True` | reproduce `RuntimeError: CUDA driver error: operation not supported` (exit 1, 2.16 s) |

**Detalii E2:**
- Primul pas e **exact apelul care pica în jobul 2**: `torch.as_tensor([(6,4),(3,2)]).cuda()`.
- Urmează o alocare de 1 GiB și un matmul bf16 4096² cu rezultat finit.
- Rulează sub cap-ul cozii (`apply_vram_budget`, fracție 0.2). Peak-ul a fost 1.141 GiB alocat / 1.143 GiB rezervat, pe `NVIDIA H200-17C`, torch `2.11.0+cu128`.

**Ce arată D1:** variabila e cauza și pe driverul curent, deci fix-ul e cauzal, nu o coincidență. Copilul rulează **înainte** ca procesul-părinte să inițializeze CUDA (`cuda_initialized_before=false`). Nu au existat niciodată două contexte CUDA simultan (§3.4). După job, pe GPU rămân doar cele 4 procese `gnome-remote-desktop-daemon`.

**Igienă:**
- `third_party/*`: `git status --porcelain --ignored` = 0 în toate cele 4 repo-uri. Toate rulările au fost cu `-B`, iar copilul D1 cu `-I -B`.
- N-am atins `02_DOCUMENTATIE_ARTUR/`, HOLDOUT, `manifests/`, `eval/`, `protocol/` sau `baselines/`.
- Nu există un run Forge, pentru că e un test de infrastructură, nu un experiment. E la fel ca joburile de verificare MSDA din iter #3.

## 2. Consecințe
- **Workaround-ul nu mai e necesar:** `--env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` poate lipsi din joburi. Contractul de mediu din handoff-ul iter #4, §4, rămâne valabil pentru `TORCH_HOME`, `-B` și `NO_ALBUMENTATIONS_UPDATE`.
- **Ce se deblochează:** rerularea `G0-07a` (MSDA) și `G0-07d` (forward D-D).
- **`--allow-dirty-debug` rămâne în `ExecStart`:** se aplică doar joburilor P2. Joburile P0/P1 (`G0-07d`, freeze) cer în continuare un arbore curat, deci după commit-ul orchestratorului.

## 3. Starea criteriilor G0 (verificată)
| Criteriu | Stare |
|---|---|
| Deps UEM + import lanț (CPU) | ✅ (iter #1) |
| `MSDeformAttn` SM 9.0 pe GPU | 🟡 corectitudinea e dovedită (iter #3) și alternativa B aprobată (audit iter #4). Rămâne rerularea dintr-un arbore curat + `forward_vs_ref` pe fiecare D |
| Coada GPU funcțională fără workaround | ✅ (iter #5, în review) |
| Checkpoint-uri D-D + DINOv2 fixat offline | ✅ (iter #4, APPROVED). Rămân observațiile din audit: dovada C1 salvată, `chmod a-w` pe ckpt și re-hash în runner |
| Date | 🟡 prezente; manifeste ❌ (`G0-07c`) |
| Runner de inferență D-D | ❌ |
| Forward D-D pe 20 de cadre prin coadă + Forge | ❌ (fără run ID Forge) |
| Freeze `verify_hashes.py generate` | ❌ |

**G0 NU este gata pentru audit și nu propun tranziția la G1.**

## 4. Pasul următor propus (iter #6, unul singur)
Propun runner-ul de inferență `src/roadobs/inference/uem_dd.py`:
- folosește `restricted_load` + re-hash al ckpt-ului, `install_network_guard`, `TORCH_HOME` fixat și pre-check-ul pe digest-ul arborelui hub;
- face sliding window 518×1036 cu stride 140, ca la upstream;
- ține harta de scor `float32` doar în memorie, cu `assert isfinite`.

Ca test, îl rulez **prin coadă**, P2, pe 1 cadru RA-60. Coada merge acum, deci nu mai e nevoie de un test doar pe CPU. Abia apoi vine `G0-07d`: 20 de cadre, P1, arbore curat, cu Forge.

**Paralel:**
- **Gemini:** manifestele `G0-07c` cu `seq_id` și confirmarea provenienței datelor.
- **Astra:** review pentru `G0-08`, inclusiv pentru argumentul de ownership de la §1.
