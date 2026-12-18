# Skeny `data.py` na clusteru Chimera (MFF UK)

`LOGIN` = přihlašovací jméno do SIS (malými písmeny), heslo je stejné jako do SIS.

## Jak to funguje

- Běhy jsou definované v `runs.py` (sítě, počty úloh, čas a paměť) a spouští se jménem, např. `python runs.py L3N8`.
  Kde se počítá, určuje `run_on` v `runs.py`. Výchozí `"auto"` odesílá úlohy tam, kde existuje příkaz `sbatch`
  (login node clusteru), a jinde (notebook) spustí `data.py` přímo v terminálu: jeden proces projde celou mřížku
  bod po bodu. Stejné soubory tak fungují na notebooku i na Chimeře bez úprav. Jediné nastavení specifické pro Chimeru
  je oddíl `partition = "ffa"` v `runs.py`.
- Na **login node** `hpc.troja.mff.cuni.cz` se jen upravují soubory a odesílají úlohy. **Nic se na něm nepočítá.**
  Výpočty spouští plánovač SLURM na výpočetních uzlech.
- Jeden sken = jeden **job array** s mnoha malými úlohami (1 jádro, zhruba hodina). Úloha `i` z `n` počítá body
  mřížky `k`, pro které `k % n == i`. Plánovač krátké jednojádrové úlohy snadno vmáčkne do mezer mezi velkými
  (tzv. backfill), takže se spustí dřív než jedna velká úloha.
- Každý bod se uloží hned, jak je spočítaný (`data/..._evals/U=..._g=....npz`). Když úloha skončí předčasně
  (vypršel čas, došla paměť, zrušení), stačí **odeslat stejný příkaz znovu**: hotové body se přeskočí.
- CSV řádky si každá úloha píše do vlastního souboru v `data/..._parts/` (do jednoho souboru by si úlohy navzájem
  přepisovaly zápisy). Po doběhnutí se spojí příkazem `python runs.py merge`.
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

Volitelné: 441 z 1681 bodů běhu `L4N7` je už spočítaných ve starém skenu. Nahraj je, ať se nepočítají znovu:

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

Bod `L=3, N=11` trval v prvním testu 15 s (na notebooku 104 s). Úlohy v `runs.py` mají limit času
dost velký i pro uzel stejně pomalý jako notebook.

## 5. Běhy

```bash
python runs.py L3N8        # L = 3, srovnání velikosti (N = 8, 11, 14 mají stejné N mod 3)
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

Za jméno běhu lze připsat další volby pro `sbatch`, které přepíšou výchozí, např. `--mem=4G`.
Nebo `--partition=ffa-preempt` (výchozí oddíl je `partition` v `runs.py`): tenhle oddíl pokrývá celý cluster,
ale úlohu z něj může vlastník uzlů přerušit. Přerušení nevadí, stačí pak příkaz odeslat znovu.
**`--array` neměň**, počet úloh určuje, které body která úloha počítá.

Sledování:

```bash
squeue --me                                                    # čekající a běžící úlohy
sacct -j JOBID --format=JobID,State,Elapsed,TotalCPU,AllocCPUS,MaxRSS   # doběhlé: COMPLETED / TIMEOUT / OUT_OF_MEMORY
                                       # (paměť MaxRSS je na řádcích .batch; TotalCPU má být zhruba Elapsed x AllocCPUS)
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

Bod se rozdělí na 3 úlohy, jednu na každý blok κ (bloky 25 392): úloha potřebuje polovinu paměti a třetinu času
proti výpočtu celého bodu. Každá úloha má `--mem=27G` a `--time=4:00:00` (odhad ~1,6 h ze škálování ~n³
z bloků 4800, limit je dvojnásobek s rezervou). Po doběhnutí prvních úloh se podívej na skutečný čas a paměť:
`sacct --name=L3N22_U-5_g2.5_gm2_k0 --format=JobID,State,Elapsed,MaxRSS`.

`python runs.py point4 <U> <γ₊> <γ₋>` je totéž pro L = 4, N = 10: 4 úlohy (κ = 0, 1, 2, 3), bloky ~20 450,
`--mem=20G`, `--time=2:30:00` (odhad ~50 min na blok). Vlastních čísel je zhruba stejně jako u L = 3, N = 22
(81 796 proti 76 176). N = 11 by mělo bloky 33 124 (~46 GB a ~8 h na úlohu). Soubory pak mají v názvu `L4_N10`.

Až doběhnou všechny úlohy, `python runs.py evals` spojí bloky každého bodu do jednoho souboru
v `data/evals/`, pojmenovaného stejně jako soubory z `test.py` (např.
`circulation_L3_N22_ncut22_J1_U-5_f0.7_det1_gamma(0.0, 0.0, 0.0, 2.5, 2.0, 0.3).npz`). Ty stáhni
(`tar czf N22.tgz data/evals/*_N22_*`, pro L = 4 `tar czf N10.tgz data/evals/*_L4_N10_*`) a přidej do seznamu souborů v `analyze_evals.py`.

Stejný bod neposílej znovu, dokud jeho úlohy čekají nebo běží (stejné bloky by se počítaly dvakrát).
Po TIMEOUT pošli stejný příkaz znovu s delším limitem, např. `python runs.py point -5 2.5 2 --time=8:00:00`.
Hotové bloky se přeskočí.

Na notebooku (`run_on` lokálně) spočítá stejný příkaz bloky κ v terminálu jeden po druhém a na konci je sám spojí
do `data/evals/`. Jeden blok N = 22 ale potřebuje ~19 GB paměti, do notebooku se nevejde.

## 5c. Přepočet bodů γ₊ = γ₋

Na řádku γ₊ = γ₋ (`g_circ_p = g_circ_m`, např. γ₊ = 0 při γ₋ = 0) je navíc symetrií zrcadlení (parita π).
Sektory κ = 0 (pro sudé L i κ = L/2) se tam rozpadají na dva nezávislé bloky π = ±1. Dřívější verze je nechávala
v jednom bloku, takže statistika těchto bodů byla špatná. Teď je `BoseHubbard.build_L_blocks` rozdělí
(popisky bloků `(N, N, κ, π)`). Body uložené před touto změnou se při dalším spuštění skenu přepočítají samy,
ostatní body se přeskočí. Výsledky mimo řádek γ₊ = γ₋ se nemění.

1. Nahrát nový kód (jako v kroku 3): `BoseHubbard.py basis_models.py data.py` a složku `chimera`. Úlohy, které ještě
   čekají ve frontě, nevadí: novým kódem spočítají řádek γ₊ = γ₋ rovnou správně. Jen ho nenahrávej ve chvíli, kdy se
   úlohy rozbíhají: úloha, která by načetla napůl starý a napůl nový kód, spadne. Pak stačí příkaz odeslat znovu.
2. Odeslat znovu stejné příkazy jako u původních běhů, např. `python runs.py L3N8`, `L3N14`, `L3N11gm2`,
   `L3N11gm4`, `L4N7fine`, `L4N8fine`. Každý přepočítá jen body řádku γ₊ = γ₋ (81, resp. 41 bodů), zbylé úlohy skončí
   za pár sekund.
3. Po doběhnutí `python runs.py merge` a stažení jako v kroku 6. Nové řádky CSV píšou úlohy do
   `..._parts/parity<úloha>.csv`, `merge` je čte poslední a u každého bodu nechá poslední řádek.

Sken `L3N11` s γ₋ = 0 byl spočítaný na notebooku a jeho řádek γ₊ = 0 je už přepočítaný (všech 81 bodů je rozdělených
podle parity). Na Chimeře ho znovu neposílej: nejsou tam jeho vlastní čísla, takže by se počítal celý.

Jiné skeny spočítané jen na notebooku se přepočítají tamtéž, stačí jen jejich řádek (nový řádek CSV se připíše
na konec, `load_grid` použije poslední řádek bodu), např. `python data.py --L 4 --N 5 --U -25 0 101 --g 0 0 1`.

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

Domovský adresář má limit 10 GB (tvrdý limit 15 GB). Všechny běhy výše zaberou dohromady asi 4 GB (z toho `L3N14fine` asi 1,5 GB) a venv necelý 1 GB.
Pro větší data si lze vyžádat složku `/work/LOGIN` (Chimera GitLab work items) a nasměrovat na ni výstupy:
`mv ~/dipl/data /work/LOGIN/data && ln -s /work/LOGIN/data ~/dipl/data`.

Odkazy: https://cluster.karlin.mff.cuni.cz/chimera/ , https://www.hpc.cuni.cz/chimera/
