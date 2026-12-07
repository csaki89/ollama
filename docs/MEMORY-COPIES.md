# A súlyok példányai a RAM-ban és a hideg betöltés ideje (felmérés, DECISIONS 145)

Állapot: felmérés, a viselkedés nem változott. Új csak a naplózás (llama.cpp fork DECISIONS 67, Ollama DECISIONS 145). A számok egy NAS-napló `model buffer size` soraiból és a betöltő forrásából (`src/llama-model-loader.cpp`, `create_tensor` / `buft_for_tensor`) származnak, auto zones + dual-buffer + `--park` mellett, rövid (4096 cellás) kezdő KV-val.

## 1. Hol vannak a súlyok, és hány példányban

A betöltő minden súlyhoz annyi tenzort hoz létre, ahány helyen kell. A példányok saját pufferbe kerülnek:
- **VRAM** (`ROCm0`): a GPU-n számoló súlyok.
- **Rögzített host-puffer** (`ROCm_Host`, pinned, eredeti formátum; a `/proc/<pid>/smaps_rollup`-ban `Shmem`): ROCm alatt a rögzített host-memória megosztott anonim leképezés, ezért `Shmem`-ként látszik.
- **`CPU_REPACK`** (a CPU-hoz átrendezett formátum; `Anon`).
- **`CPU`** (eredeti formátum, lapozható; `Anon`): a nem repackelhető súlyok CPU-s ikre.

A zónák (DESIGN-3zone):
- **3. zóna:** a betöltéskor CPU-n lévő súlyok.
- **2. zóna (flex):** GPU-n vannak, de a K/V növekedésekor a CPU-ra mehetnek.
- **1. zóna:** csak a park mozgatja őket.

| Rész | Példányok | qwen3-coder:30b (17 690 MiB) | gpt-oss:20b (13 141 MiB) |
|---|---|---|---|
| 3. zóna, repackelhető | `CPU_REPACK` + `ROCm_Host` (dual-buffer másolat) | 6 588 MiB | 3 227 MiB |
| 3. zóna, a többi | `ROCm_Host` (ez maga a súly) | 2 215 MiB | 1 114 MiB |
| 2. zóna, repackelhető | VRAM + `CPU_REPACK` (iker) + `ROCm_Host` (host-másolat) | 6 323 MiB | 3 093 MiB |
| 2. zóna, a többi | VRAM + `CPU` (iker, eredeti formátum) | 1 600 MiB | 8 MiB |
| 1. zóna | VRAM + `ROCm_Host` (park-másolat) | 965 MiB | 5 699 MiB |

Ellenőrzés a napló puffersoraival:
- **coder:** `ROCm_Host` 16 091, `CPU_REPACK` 12 911, `CPU` 1 600 és VRAM 8 888 MiB. Mind a négy összeg kijön a táblázatból.
- **gpt-oss:** `ROCm_Host` 13 133, `CPU_REPACK` 6 320 és VRAM 8 800 MiB.

A sorok összege mindkét modellnél a fájlméret.

**A RAM-ban:**
- Az eredeti formátumú példány (`ROCm_Host` + `CPU`) minden súlyból pontosan egy, összesen tehát egy teljes modellméret.
- Erre jön a repackelt példány a 3. zónából és a 2. zóna repackelhető súlyaiból.
  - **coder:** 30 602 MiB, vagyis 1,73×; mérve Shmem 15,9 + Anon 14,4 GiB.
  - **gpt-oss:** 19 461 MiB, vagyis 1,48×; mérve Shmem 13,0 + Anon 7,1 GiB.
- Az Anon többlete a pufferekhez képest a CPU-s compute-puffer és a slot-állapot.
- A prompt-cache külön tétel, lásd a 4. pontot.

**Rövid kontextusnál** (a flex-sáv a GPU-n):
- A 2. zóna súlyai háromszor léteznek: VRAM, rögzített másolat, repackelt iker.
- Az 1. zóna súlyai kétszer: VRAM és park-másolat.
- A 3. zóna súlyai kétszer: rögzített és repackelt.

**Hosszú kontextusnál** a K/V helyet kér, és a flex-rétegek a CPU-ra mennek.
- A VRAM-példányuk felszabadul, a RAM-ban nem változik semmi, mert az iker és a host-másolat végig megvan.
- A max kontextusnál a coder GPU-n maradó súlya kb. 1 GiB (az 1. zóna), a gpt-oss-é kb. 5,6 GiB.

**Parkolva:** VRAM-példány nincs, a RAM ugyanannyi. A demote az 1. zónát is repackeli, ez új `CPU_REPACK` foglalás: a coderen +965 MiB, a gpt-oss-on +5 699 MiB.

## 2. Melyik példány mire kell, és mikor redundáns

| Példány | Mire kell | Mikor redundáns |
|---|---|---|
| 3. zóna rögzített | op offload: a prefill a GPU-n számol vele, a DMA a rögzített memóriából megy | soha: e nélkül a prefill ezeken a rétegeken a CPU-n menne, a repackelt példánnyal (a fork korábbi NAS-mérésében, qwen3-vl:8b, 1,2–1,6× lassabb prompt) |
| 3. zóna repackelt | CPU-s generálás | soha: az eredeti formátummal a CPU-s generálás 1,4–2× lassabb volt (fork CLAUDE.md, „Mért tények”) |
| 2. zóna repackelt iker | CPU-s generálás, ha a réteg le van véve vagy a modell parkol | amíg a réteg a GPU-n van és a modell nem parkol (a tipikus, rövid kontextusú állapot) |
| 2. zóna rögzített host-másolat | a réteg visszatöltése a GPU-ra (DMA, nem fájlolvasás); op offload, amíg le van véve; unpark | amíg a réteg a GPU-n van és a modell nem parkol |
| 2. zóna `CPU` iker (nem repackelhető) | CPU-s számítás levéve vagy parkolva, és a visszatöltés forrása | amíg a réteg a GPU-n van |
| 1. zóna park-másolat | unpark (DMA-forrás); parkolva a CPU ebből számol | amíg a modell nem parkol |
| VRAM | GPU-s számítás | — |

**A tipikus állapotban** (a modell aktív, a kontextus rövid) redundáns:
- **qwen3-coder:30b:** 14,9 GiB. Ebből a 2. zóna ikre és host-másolata 13,9 GiB, a park-másolat 0,9 GiB.
- **gpt-oss:20b:** 11,6 GiB. Ebből 6,0 GiB a 2. zónáé, 5,6 GiB a park-másolat.

A nem redundáns mag a 3. zóna két példánya: a codernél 15,0 GiB (0,87×), a gpt-oss-nál 7,4 GiB (0,58×).

## 3. Mi hagyható el vagy állítható elő igény szerint (nincs megvalósítva)

**A. A 2. zóna repackelt ikre igény szerint.** Ez a legolcsóbb nagy nyereség.
- **Mi változna:** a réteg levételekor a rögzített host-másolatból készülne a repack. Ugyanez az út már létezik az 1. zónára: a demote.
- **Nyereség:** coder 6,2 GiB, gpt-oss 3,0 GiB. A coder így 1,37×, a gpt-oss 1,25× lenne.
- **Ár, a levétel:** egy levétel a repack idejével nő. Ezt a `CPU_REPACK` `set` ideje mutatja a betöltési naplóban: MiB / ms adja egy réteg idejét (a coderen egy egész réteg kb. 370 MiB). Ha a repack háttérszálon fut, addig a CPU a rögzített példányból számol: ez a rétegeken 1,4–2× lassabb generálás, a prefill nem lassul (op offload).
- **Ár, a park:** parkolva a flex-rétegek is a rögzített példányból számolnak a demote-ig, mint ma az 1. zóna.
- **Kockázat:** a repack foglalása a levétel pillanatában kér RAM-ot. Ha nincs, a réteg a rögzített példányból számol tovább. Ez nem csendes visszaesés, naplózni kell.

**B. A rögzített GPU-formátumú másolatok** (1. zóna park-másolat, 2. zóna host-másolat) **csak parkoláskor vagy levételkor, a VRAM-ból letöltve.**
- **Nyereség:** az aktív modellnél coder 7,1 GiB, gpt-oss 8,6 GiB. Ha a 2. zóna `CPU`-ikrei is így készülnek, A-val együtt egy aktív modell RAM-igénye a 3. zóna két példánya lenne: coder 15,0 GiB, gpt-oss 7,4 GiB.
- **Parkolva** a teljes GPU-rész rögzített példánya kell. A+B-vel ez coder 23,7 GiB (1,37×), gpt-oss 16,0 GiB (1,25×). Ennyi az A önmagában is; a B az aktív modellen nyer.
- **Ár:** a park ideje a letöltés (a GPU-rész, kb. 9 GiB) és egy ekkora rögzített foglalás ideje lesz. A foglalás idejét a betöltési napló `ROCm_Host` `alloc` értéke mutatja. A mostani park 0,1–0,7 s, ez várhatóan néhány s-ra nő.
- **A nagyobb kockázat:** a parkhoz akkor kell RAM, amikor egy másik modell helyet kér.
  - A park mindent vagy semmit módon csak akkor indulhat, ha a foglalás sikerült. Különben marad a folyamatszintű csere.
  - A RAM-tervnek a parkolandó modell GPU-részét is be kell terveznie.
- **A flex-levétel** ugyanígy: letöltés plusz repack, rétegenként.

**C. A 3. zóna egyik példányának elhagyása:** nem kis áron oldható meg.
- **Rögzített példány nélkül** nincs op offload, a prefill ezeken a rétegeken a CPU-n megy.
- **Repackelt példány nélkül** a generálás ezeken a rétegeken lassabb.
- **Egyetlen kiút a GPU-oldali visszarendezés:** az op offload a repackelt bájtokat töltené fel, és egy GPU-kernel rendezné vissza.
  - **Típusonkénti kernel kell** a HIP- és a Vulkan-backendhez, a repack minden típusára (Q4_K, Q4_0, IQ4_NL, Q8_0, MXFP4 …).
  - **A repack-puffernek is rögzítettnek kell lennie**, különben a feltöltés lapozható memóriából lassabb.
  - **Nyereség:** coder 6,4 GiB, gpt-oss 3,2 GiB.

**D. Ami nem nyer RAM-ot:**
- A rögzített példány lapozhatóra cserélése csak a `Shmem`-et teszi `Anon`-ná, a RAM ugyanannyi marad.
- A 2. zóna `CPU`-ikrei (coder 1,6 GiB) már most az egyetlen host-példányaik.

## 4. A prompt-cache és a RAM-terv

- **A limit:** a llama-server alapból 8192 MiB RAM-os prompt-cache-t tart futónként (`--cache-ram`).
  - A tokenkorlát n_ctx, de a méretkorlát dönt.
  - Egy bejegyzés a prompt K/V-állapota. A coderen ez 96 KiB/token: 48 réteg × 4 KV-fej × 128 × 2 × 2 bájt. Egy 26,8k-s prompt így 2,5 GiB, a limit kb. 85k token.
  - Az Ollama `--cache-ram`-ot csak a döntési modelleknek ad (0), a többinél az alapérték marad.
- **A RAM-terv** („RAM plan for the load”) **nem számolja be:**
  - A `need` a súlyokból jön (fájlméret, park-másolatok), illetve a legutóbbi betöltéskor látott `model buffer` összegből.
  - Az ürítési jelöltek mérete a `totalSize − vramSize` becslés.
  - A futók jelenlegi prompt-cache-e a `used`-ban benne van, mert valódi foglalás. A jövőbeli növekedése nincs benne.
  - A parkolt futó is megtartja a cache-ét, a folyamat él.
- **Az eltérés felső korlátja:** futónként 8 GiB mínusz a terv pillanatában már foglalt rész. Négy betöltött modellnél legfeljebb kb. 32 GiB a tervhez képest.
  - Ehhez jönnek a slot kontextus-checkpointjai (max. 32), SWA- és hibrid modelleknél.
  - Az ürítés többet szabadít fel, mint amit a terv vár, mert a jelölt cache-ét is elviszi. Ez viszont csak utólag segít.
  - A llama-server saját RAM-őre (dual-buffer költségvetés) sem számol a cache-sel.
- **Késleltetés is:** minden új feladat előtt a tétlen slot a cache-be mentődik. Az mt29-ben ez 26,8k tokennél kérésenként 1,35–1,39 s volt.
- **Javaslat (nincs megvalósítva):**
  - Az Ollama adja át a `--cache-ram`-ot a configból: modellenként vagy globálisan, egy slotos futónál kicsi értékkel vagy 0-val.
  - A RAM-terv számolja be a `need`-be: `min(cache_ram, n_ctx × bájt/token)`.

## 5. A hideg betöltés ideje

**Ami a meglévő naplóból már látszik** (coder):
- A kérésből 1,6 s ment el a llama-server indításáig.
- A llama-server 49,1 s alatt indult el.
- Ebből a két fit-futás (auto zones) 4,7 s; a gpt-oss-nál 8,3 s.
- A többi (súlyok, kontextus, warmup) időbélyeg nélküli sorokban van, ezért eddig nem volt szétbontható.

**Az új naplósorok:**
- **Ollama, `dualbuf: load timing`:**
  - `since_request`: a kérés érkezésétől a futó elkészültéig.
  - `before_load`: sor, elhelyezés, hely a kártyán és a RAM-ban, más modellek parkja.
  - `load`: a folyamat indítása és a llama-server betöltése.
- **llama-server, `common_init_from_params: load timing`:** fit, modell, kontextus (K/V, compute-pufferek), warmup.
- **llama-server, `load_tensors: load timing: <puffer>`:** pufferenként:
  - foglalás (`alloc`; a `ROCm_Host` foglalása a rögzítés);
  - fájlolvasás (és GiB/s);
  - `set` (a `CPU_REPACK`-nél ez a repack, a host-puffereknél 0, mert oda közvetlenül olvas; a VRAM-nál az aszinkron feltöltés indítása);
  - feltöltés-várakozás (`upload wait`: a GPU-ra menő DMA);
  - összesen.
- **llama-server, `load_tensors: load timing: placement and tensors …, buffer allocation …, data …`:** összesítő, benne az összesen olvasott GiB.
- **llama-server, `load timing: load_model`:** a teljes szerveroldali betöltés. Az Ollama „llama-server started in” idejéből levonva a folyamat indulása (backendek, HTTP) marad.

**Ami a forrásból már most biztos: minden példányt külön olvas a fájlból.**
- A betöltő név szerint keresi a súly adatát, és a dual-, iker-, host- és park-példányok ugyanazzal a névvel külön kontextusokban vannak.
- Egy hideg betöltésben ezért a coder kb. 38,6 GiB-ot olvas (17,3 eredeti + 12,6 a repackhez + 8,7 a GPU-ra), a gpt-oss kb. 27,6 GiB-ot.
- A repack (`CPU_REPACK` `set`) tenzoronként egy szálon fut.
- A GPU-feltöltés 4 × 1 MiB-os rögzített átmeneti pufferen át megy.

**Mi gyorsítható, és milyen áron** (a nagyságrendeket a NAS-on az új sorok döntik el):
1. **Egyszeri olvasás:**
   - **Mi változna:** minden súlyt egyszer olvasna a rögzített példányba, a többi példány ebből készülne: a repack memóriából, a GPU-ra DMA közvetlenül a rögzített példányból, átmeneti puffer nélkül.
   - **Nyereség:** a coderen kb. 21 GiB-tal kevesebb olvasás és memcpy.
   - **Ár:** a `load_all_data` sorrendje változik (előbb a host-pufferek, utána a belőlük származók). Futásidejű ára nincs.
2. **Párhuzamos repack:** tenzoronként párhuzamosan, szálkészlettel. A betöltés alatt a CPU amúgy is szabad. Ára nincs, csak kód.
3. **A rögzített foglalás:**
   - **Ha az `alloc` jelentős:** a foglalás átfedhetne az olvasással (előbb a VRAM-ot és a `CPU_REPACK`-et tölti, közben foglal), vagy kisebb darabokban történhetne.
   - **Ár:** a foglalás nem lesz atomi. A RAM-őr becslése marad a döntés alapja.
4. **Nagyobb átmeneti pufferek a GPU-feltöltéshez:** ha az `upload wait` nagy, például 4 × 64 MiB, ami 256 MiB rögzített memória a betöltés idejére. Az 1. pont után nem kell.
5. **A fit eredményének megőrzése:**
   - **Mi változna:** a fit eredménye modellre, eszközre és szabad VRAM-sávra vetítve megőrizhető lenne. Ez a betöltésenkénti 4,7–8,3 s kétszeri fit.
   - **Ár:** elavult elhelyezés, ha a VRAM-állapot más. A biztonságos változat csak akkor használja, ha a szabad VRAM a mentett ± tartalékon belül van, különben újrafuttatja.
6. **Ollama-oldali `before_load`:** ezt az új sor mutatja. Ha nagy, a placement- és park-lépések naplója bontja tovább (ezeknek már van időbélyegük).

**Egy támpont a laptopról** (CPU-build, qwen2.5-1.5B Q4_K_M, `--load-mode none`; ez nem NAS-mérés):
- A repack 597 MiB-ot 630 ms alatt rendezett át, kb. 0,9 GiB/s egy szálon.
- Ugyanilyen sebességgel a coder 12,6 GiB-os repackje 13–14 s lenne a 49 s-ból.

**Mérendő a NAS-on** (a NAS-tesztet nem ez a munka írja): egy hideg betöltés a coderrel és a gpt-oss-szal, ezek a sorok:
- `load_tensors: load timing:` pufferenként. A `ROCm_Host` `alloc` a rögzítés ideje; a `CPU_REPACK` `set` a repack; a `ROCm0` `upload wait` a DMA; a `file read` GiB/s-a megmutatja, hogy page cache-ből vagy lemezről olvas.
- Az összesítő sor.
- `common_init_from_params: load timing:` (fit, model, context, warmup).
- `load timing: load_model`.
- Az Ollama `dualbuf: load timing` sora (`before_load`, `load`) és a „llama-server started in”.

Ezekből dönthető el, melyik gyorsítás éri meg a legtöbbet.
