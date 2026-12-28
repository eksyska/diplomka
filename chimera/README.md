# `data.py` scans on the Chimera cluster (MFF UK)

English version first, Czech verison below.

`LOGIN` = your SIS login name (lowercase), the password is the same as for SIS.

## How it works

- The runs are defined in `runs.py` and started by name, e.g. `python runs.py L3N8`. `run_on = "auto"` submits
  jobs where `sbatch` exists (the login node) and computes in the terminal everywhere else. The only Chimera-specific
  setting is `partition = "ffa"`.
- The **login node** `hpc.troja.mff.cuni.cz` is only for editing files and submitting jobs. **Nothing is computed on
  it.** The SLURM scheduler runs the computations on the compute nodes.
- One scan = one **job array** of small jobs (1 core, about an hour), job `i` of `n` computes the points `k % n == i`.
- Every point is saved right away (`data/..._evals/U=..._g=....npz`). If a job ends early, just **submit the same
  command again**: finished points are skipped.
- Each job writes its CSV rows to its own file in `data/..._parts/`, `python runs.py merge` joins them when the jobs
  are done.
- The jobs use the same Python that runs `runs.py`. So always activate the venv before `python runs.py ...`
  (`source ~/venv-dipl/bin/activate`, step 2), otherwise the jobs fail right at `import numpy`.

## 1. Account (once)

1. New account: change your password in CAS UK at least once.
2. The cluster account is created by your first login to JupyterHub: https://hpc.troja.mff.cuni.cz:8000
3. From PowerShell: `ssh LOGIN@hpc.troja.mff.cuni.cz`

## 2. Python (once, on the login node)

```bash
module avail python        # is there Python >= 3.10? then:  module load <name>
                           # (and uncomment the same line in chimera/scan.sbatch)
python3 --version          # otherwise the system python3 is enough (Rocky Linux 9: 3.9)
python3 -m venv ~/venv-dipl
source ~/venv-dipl/bin/activate
pip install --upgrade pip
pip install numpy scipy matplotlib pandas qutip
```

## 3. Uploading the code (from the laptop, PowerShell in the `code` folder)

```powershell
ssh LOGIN@hpc.troja.mff.cuni.cz "mkdir -p dipl/data"
scp BoseHubbard.py basis_models.py config.py data.py math_funcs.py models.py outputs.py qm_statistics.py runs.py LOGIN@hpc.troja.mff.cuni.cz:dipl/
scp -r chimera LOGIN@hpc.troja.mff.cuni.cz:dipl/
```

Optional: the finished `L4N7` points of an old scan, so that they are not computed again:

```powershell
tar czf L4N7.tgz data/scan_U_gcircp_circulation_L4_N7_J1_gm0.0.csv data/scan_U_gcircp_circulation_L4_N7_J1_gm0.0_evals
scp L4N7.tgz LOGIN@hpc.troja.mff.cuni.cz:dipl/
ssh LOGIN@hpc.troja.mff.cuni.cz "cd dipl && tar xzf L4N7.tgz && rm L4N7.tgz"
```

Careful: a job loads `data.py` only when it starts. While any jobs are waiting in the queue, don't change anything in
`~/dipl` that changes the computation.

## 4. Test (about 5 minutes)

```bash
cd ~/dipl
source ~/venv-dipl/bin/activate   # after every login, before python runs.py ...
python runs.py test
squeue --me                  # PD = pending, R = running; reason Priority/Resources = waiting for a free core
cat logs/test_*_0.out        # when done: the time of each point is at the end of its line
```

A point `L=3, N=11` took 15 s in the first test (104 s on the laptop).

## 5. Runs

```bash
python runs.py L3N8        # L = 3, N = 8 (N = 8, 11, 14: the same N mod 3)
python runs.py L3N11       #   N = 11 (computed on the laptop, on Chimera it would be computed in full)
python runs.py L3N14       #   N = 14 on a 41 x 41 grid ...
python runs.py L3N14fine   #   ... and refined to 81 x 81 like the other runs (finished points are reused)
python runs.py L4N7        # L = 4, N = 7 on a 41 x 41 grid ...
python runs.py L4N7fine    #   ... and refined to 81 x 81 (finished points are reused)
python runs.py L4N8        # L = 4, N = 8 first on 21 x 21 (time and memory not measured, check the first jobs) ...
python runs.py L4N8fine    #   ... and later refined to 41 x 41 (finished points are reused)
python runs.py L3N11gm2    # gamma_- = 2, gamma_+ from 2 to 7
python runs.py L3N11gm4    # gamma_- = 4, gamma_+ from 4 to 9
```

Options for `sbatch` can follow the run name (they override the defaults), e.g. `--mem=4G` or
`--partition=ffa-preempt` (the whole cluster, but the owner of the nodes can interrupt the job; then just submit the
command again). **Don't change `--array`**, it decides which points each job computes.

Monitoring:

```bash
squeue --me                                                    # pending and running jobs
sacct -j JOBID --format=JobID,State,Elapsed,TotalCPU,AllocCPUS,MaxRSS   # finished: COMPLETED / TIMEOUT / OUT_OF_MEMORY
                                       # (MaxRSS is on the .batch lines)
ls data/scan_U_gcircp_circulation_L3_N8_J1_gm0.0_evals | wc -l # number of finished points
scancel JOBID                                                  # cancel the whole run
```

Jobs with TIMEOUT or OUT_OF_MEMORY: submit the same command again (for OUT_OF_MEMORY with a larger `--mem`).

## 5b. Single points L = 3, N = 22 and L = 4, N = 10 (like the files of `test.py` in `data/evals`)

`python runs.py point <U> <γ₊> <γ₋>` computes one point of L = 3, N = 22, e.g.

```bash
python runs.py point -5 2.5 2      # U = -5, γ₊ = 2.5, γ₋ = 2
python runs.py point -10 1 0       # another point = another command, right after the first one is fine
```

The point is split into 3 jobs, one per block κ (blocks of 25 392), each with `--mem=27G` and `--time=4:00:00`
(estimate ~1.6 h). Actual time and memory: `sacct --name=L3N22_U-5_g2.5_gm2_k0 --format=JobID,State,Elapsed,MaxRSS`.

`python runs.py point4 <U> <γ₊> <γ₋>` is the same for L = 4, N = 10: 4 jobs (κ = 0, 1, 2, 3), blocks of ~20 450,
`--mem=20G`, `--time=2:30:00`. The files have `L4_N10` in their names.

When all jobs are done, `python runs.py evals` joins the blocks of every point into one file in `data/evals/` (named
like the files of `test.py`). Download them (`tar czf N22.tgz data/evals/*_N22_*`, for L = 4
`tar czf N10.tgz data/evals/*_L4_N10_*`) and add them to the file list in `analyze_evals.py`.

Don't submit the same point again while its jobs are pending or running (the same blocks would be computed twice).
After a TIMEOUT submit the same command again with a longer limit, e.g. `python runs.py point -5 2.5 2 --time=8:00:00`.
Finished blocks are skipped.

On the laptop the same command computes the blocks κ one after another and joins them itself, but an N = 22 block
needs ~19 GB of memory.

## 5c. Recomputing the points γ₊ = γ₋

On the line γ₊ = γ₋ the sectors κ = 0 (for even L also κ = L/2) split by parity into blocks π = ±1 (`(N, N, κ, π)`).
Points stored without this split are recomputed automatically the next time the scan runs, the others are skipped.

1. Upload the new code (as in step 3): `BoseHubbard.py basis_models.py data.py` and the `chimera` folder. Not while
   jobs are starting (a job that loads half old and half new code fails; then just submit the command again).
2. Submit the same commands as for the original runs again, e.g. `python runs.py L3N8`, `L3N14`, `L3N11gm2`,
   `L3N11gm4`, `L4N7fine`, `L4N8fine`. Only the line γ₊ = γ₋ is recomputed.
3. When done, `python runs.py merge` and download as in step 6 (`merge` reads `..._parts/parity<job>.csv` last,
   the last row of a point wins).

The scan `L3N11` (γ₋ = 0) was recomputed on the laptop, don't submit it on Chimera (it would be computed in full).

Scans computed only on the laptop are recomputed there, their line is enough, e.g.
`python data.py --L 4 --N 5 --U -25 0 101 --g 0 0 1`.

## 6. Downloading the results

On Chimera:

```bash
cd ~/dipl
python runs.py merge                                           # CSV rows of the jobs -> one CSV per scan
tar czf L3N8.tgz data/scan_U_gcircp_circulation_L3_N8_J1_gm0.0.csv data/scan_U_gcircp_circulation_L3_N8_J1_gm0.0_evals
```

On the laptop (PowerShell in the `code` folder):

```powershell
scp LOGIN@hpc.troja.mff.cuni.cz:dipl/L3N8.tgz .
tar xzf L3N8.tgz
```

Then add the `..._evals` folder to `evals_dirs` in `data.py`.

## Storage

The home directory has a limit of 10 GB (hard limit 15 GB), the runs above take about 4 GB, the venv just under 1 GB.
For larger data you can request a folder `/work/LOGIN` (Chimera GitLab work items):
`mv ~/dipl/data /work/LOGIN/data && ln -s /work/LOGIN/data ~/dipl/data`.

Links: https://cluster.karlin.mff.cuni.cz/chimera/ , https://www.hpc.cuni.cz/chimera/

---

# Skeny `data.py` na clusteru Chimera (MFF UK)

`LOGIN` = přihlašovací jméno do SIS (malými písmeny), heslo je stejné jako do SIS.

## Jak to funguje

- Běhy jsou definované v `runs.py` a spouští se jménem, např. `python runs.py L3N8`. `run_on = "auto"` odesílá
  úlohy tam, kde existuje `sbatch` (login node), jinde počítá v terminálu. Pro Chimeru je jen `partition = "ffa"`.
- Na **login node** `hpc.troja.mff.cuni.cz` se jen upravují soubory a odesílají úlohy. **Nic se na něm nepočítá.**
  Výpočty spouští plánovač SLURM na výpočetních uzlech.
- Jeden sken = jeden **job array** malých úloh (1 jádro, zhruba hodina), úloha `i` z `n` počítá body `k % n == i`.
- Každý bod se uloží hned (`data/..._evals/U=..._g=....npz`). Když úloha skončí předčasně, stačí **odeslat stejný
  příkaz znovu**: hotové body se přeskočí.
- CSV řádky píše každá úloha do vlastního souboru v `data/..._parts/`, po doběhnutí je spojí `python runs.py merge`.
- Úlohy počítají stejným Pythonem, kterým běží `runs.py`. Před `python runs.py ...` proto vždy aktivuj venv
  (`source ~/venv-dipl/bin/activate`, krok 2), jinak úlohy spadnou hned na `import numpy`.

## 1. Účet (jednou)

1. Nový účet: alespoň jednou změnit heslo v CAS UK.
2. Účet na clusteru se založí prvním přihlášením do JupyterHubu: https://hpc.troja.mff.cuni.cz:8000
3. Z PowerShellu: `ssh LOGIN@hpc.troja.mff.cuni.cz`

## 2. Python (jednou, na login node)

```bash
module avail python        # je tu Python >= 3.10? pak:  module load <jméno>
                           # (a stejný řádek odkomentovat v chimera/scan.sbatch)
python3 --version          # jinak stačí systémový python3 (Rocky Linux 9: 3.9)
python3 -m venv ~/venv-dipl
source ~/venv-dipl/bin/activate
pip install --upgrade pip
pip install numpy scipy matplotlib pandas qutip
```

## 3. Nahrání kódu (z notebooku, PowerShell ve složce `code`)

```powershell
ssh LOGIN@hpc.troja.mff.cuni.cz "mkdir -p dipl/data"
scp BoseHubbard.py basis_models.py config.py data.py math_funcs.py models.py outputs.py qm_statistics.py runs.py LOGIN@hpc.troja.mff.cuni.cz:dipl/
scp -r chimera LOGIN@hpc.troja.mff.cuni.cz:dipl/
```

Volitelné: hotové body `L4N7` ze starého skenu, ať se nepočítají znovu:

```powershell
tar czf L4N7.tgz data/scan_U_gcircp_circulation_L4_N7_J1_gm0.0.csv data/scan_U_gcircp_circulation_L4_N7_J1_gm0.0_evals
scp L4N7.tgz LOGIN@hpc.troja.mff.cuni.cz:dipl/
ssh LOGIN@hpc.troja.mff.cuni.cz "cd dipl && tar xzf L4N7.tgz && rm L4N7.tgz"
```

Pozor: úloha načte `data.py` až ve chvíli, kdy se spustí. Dokud nějaké úlohy čekají ve frontě, neměň v `~/dipl`
nic, co mění výpočet.

## 4. Test (asi 5 minut)

```bash
cd ~/dipl
source ~/venv-dipl/bin/activate   # po každém přihlášení, před python runs.py ...
python runs.py test
squeue --me                  # PD = čeká, R = běží; důvod Priority/Resources = čeká na volné jádro
cat logs/test_*_0.out        # po doběhnutí: na konci každého řádku je čas bodu
```

Bod `L=3, N=11` trval v prvním testu 15 s (na notebooku 104 s).

## 5. Běhy

```bash
python runs.py L3N8        # L = 3, N = 8 (N = 8, 11, 14: stejné N mod 3)
python runs.py L3N11       #   N = 11 (spočítaný na notebooku, na Chimeře by se počítal celý)
python runs.py L3N14       #   N = 14 na mřížce 41 x 41 ...
python runs.py L3N14fine   #   ... a zjemnění na 81 x 81 jako ostatní běhy (hotové body se použijí)
python runs.py L4N7        # L = 4, N = 7 na mřížce 41 x 41 ...
python runs.py L4N7fine    #   ... a zjemnění na 81 x 81 (hotové body se použijí)
python runs.py L4N8        # L = 4, N = 8 nejdřív na 21 x 21 (čas a paměť neměřené, zkontroluj první úlohy) ...
python runs.py L4N8fine    #   ... a později zjemnění na 41 x 41 (hotové body se použijí)
python runs.py L3N11gm2    # gamma_- = 2, gamma_+ od 2 do 7
python runs.py L3N11gm4    # gamma_- = 4, gamma_+ od 4 do 9
```

Za jméno běhu lze připsat volby pro `sbatch` (přepíšou výchozí), např. `--mem=4G` nebo `--partition=ffa-preempt`
(celý cluster, ale úlohu může vlastník uzlů přerušit, pak stačí příkaz odeslat znovu).
**`--array` neměň**, určuje, které body která úloha počítá.

Sledování:

```bash
squeue --me                                                    # čekající a běžící úlohy
sacct -j JOBID --format=JobID,State,Elapsed,TotalCPU,AllocCPUS,MaxRSS   # doběhlé: COMPLETED / TIMEOUT / OUT_OF_MEMORY
                                       # (MaxRSS je na řádcích .batch)
ls data/scan_U_gcircp_circulation_L3_N8_J1_gm0.0_evals | wc -l # počet hotových bodů
scancel JOBID                                                  # zrušit celý běh
```

Úlohy s TIMEOUT nebo OUT_OF_MEMORY: odeslat stejný příkaz znovu (při OUT_OF_MEMORY s větší `--mem`).

## 5b. Jednotlivé body L = 3, N = 22 a L = 4, N = 10 (jako soubory z `test.py` v `data/evals`)

`python runs.py point <U> <γ₊> <γ₋>` spočítá jeden bod pro L = 3, N = 22, např.

```bash
python runs.py point -5 2.5 2      # U = -5, γ₊ = 2.5, γ₋ = 2
python runs.py point -10 1 0       # další bod = další příkaz, klidně hned po sobě
```

Bod se rozdělí na 3 úlohy, jednu na blok κ (bloky 25 392), každá s `--mem=27G` a `--time=4:00:00` (odhad ~1,6 h).
Skutečný čas a paměť: `sacct --name=L3N22_U-5_g2.5_gm2_k0 --format=JobID,State,Elapsed,MaxRSS`.

`python runs.py point4 <U> <γ₊> <γ₋>` je totéž pro L = 4, N = 10: 4 úlohy (κ = 0, 1, 2, 3), bloky ~20 450,
`--mem=20G`, `--time=2:30:00`. Soubory mají v názvu `L4_N10`.

Až doběhnou všechny úlohy, `python runs.py evals` spojí bloky každého bodu do jednoho souboru v `data/evals/`
(pojmenovaného jako soubory z `test.py`). Ty stáhni (`tar czf N22.tgz data/evals/*_N22_*`, pro L = 4
`tar czf N10.tgz data/evals/*_L4_N10_*`) a přidej do seznamu souborů v `analyze_evals.py`.

Stejný bod neposílej znovu, dokud jeho úlohy čekají nebo běží (stejné bloky by se počítaly dvakrát).
Po TIMEOUT pošli stejný příkaz znovu s delším limitem, např. `python runs.py point -5 2.5 2 --time=8:00:00`.
Hotové bloky se přeskočí.

Na notebooku spočítá stejný příkaz bloky κ jeden po druhém a sám je spojí, blok N = 22 ale potřebuje ~19 GB paměti.

## 5c. Přepočet bodů γ₊ = γ₋

Na řádku γ₊ = γ₋ se sektory κ = 0 (pro sudé L i κ = L/2) dělí podle parity na bloky π = ±1 (`(N, N, κ, π)`).
Body uložené bez tohoto rozdělení se při dalším spuštění skenu přepočítají samy, ostatní se přeskočí.

1. Nahrát nový kód (jako v kroku 3): `BoseHubbard.py basis_models.py data.py` a složku `chimera`. Ne ve chvíli,
   kdy se úlohy rozbíhají (úloha s napůl starým kódem spadne, pak stačí příkaz odeslat znovu).
2. Odeslat znovu stejné příkazy jako u původních běhů, např. `python runs.py L3N8`, `L3N14`, `L3N11gm2`,
   `L3N11gm4`, `L4N7fine`, `L4N8fine`. Přepočítá se jen řádek γ₊ = γ₋.
3. Po doběhnutí `python runs.py merge` a stažení jako v kroku 6 (`merge` čte `..._parts/parity<úloha>.csv`
   poslední, u bodu platí poslední řádek).

Sken `L3N11` (γ₋ = 0) je přepočítaný na notebooku, na Chimeru ho neposílej (počítal by se celý).

Skeny spočítané jen na notebooku se přepočítají tamtéž, stačí jejich řádek, např.
`python data.py --L 4 --N 5 --U -25 0 101 --g 0 0 1`.

## 6. Stažení výsledků

Na Chimeře:

```bash
cd ~/dipl
python runs.py merge                                           # CSV řádky úloh -> jedno CSV na sken
tar czf L3N8.tgz data/scan_U_gcircp_circulation_L3_N8_J1_gm0.0.csv data/scan_U_gcircp_circulation_L3_N8_J1_gm0.0_evals
```

Na notebooku (PowerShell ve složce `code`):

```powershell
scp LOGIN@hpc.troja.mff.cuni.cz:dipl/L3N8.tgz .
tar xzf L3N8.tgz
```

Potom přidej složku `..._evals` do `evals_dirs` v `data.py`.

## Úložiště

Domovský adresář má limit 10 GB (tvrdý 15 GB), běhy výše zaberou asi 4 GB, venv necelý 1 GB.
Pro větší data lze vyžádat složku `/work/LOGIN` (Chimera GitLab work items):
`mv ~/dipl/data /work/LOGIN/data && ln -s /work/LOGIN/data ~/dipl/data`.

Odkazy: https://cluster.karlin.mff.cuni.cz/chimera/ , https://www.hpc.cuni.cz/chimera/
