# A súlyok példányai a RAM-ban, a hideg betöltés ideje és a MoE-expertek használata (felmérés, DECISIONS 145, 147; a hideg betöltés gyorsítása: DECISIONS 148; a MoE nyers adatai fájlba: DECISIONS 149, 150; az expert-cache: DECISIONS 151, 152, 153)

Állapot: felmérés; az 5. pont 1–3. gyorsítása megvalósult (DECISIONS 148, fork DECISIONS 69), a többi pont csak naplózás (llama.cpp fork DECISIONS 67 és 68, Ollama DECISIONS 145 és 147). A számok egy NAS-napló `model buffer size` soraiból és a betöltő forrásából (`src/llama-model-loader.cpp`, `create_tensor` / `buft_for_tensor`) származnak, auto zones + dual-buffer + `--park` mellett, rövid (4096 cellás) kezdő KV-val.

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

### Megvalósítva: egyszeri olvasás, párhuzamos repack, átfedés (DECISIONS 148)

**Mi változott** (részletesen: DECISIONS 148, fork DECISIONS 69):
- Minden súly egyszer jön a fájlból: az eredeti formátumú host-példányába (a rögzített dual-, flex-host- vagy park-másolat, egy `CPU`-iker), és a többi példánya ebből készül: a repack és a host-másolat munkaszálon, a GPU-ra aszinkron DMA közvetlenül a host-példányból.
- Host-példány nélkül a súly egy beolvasó pufferbe jön, és minden példánya abból készül. Egy egyedül álló GPU-súly a régi módon streamelve megy.
- A repack a hardverszálakon fut (`LLAMA_LOAD_THREADS` felülírja).
- A host-pufferek (a rögzítettek is) háttérszálon foglalódnak, ugyanazokkal a 4 GiB-os darabokkal. A betöltés egy tenzor előtt csak a darabját várja meg.
- `LLAMA_LOAD_ONCE=0` a régi betöltést adja vissza.

**Melyik típusnál készül a másolat memóriából:**
- **Minden típusnál**, mert egy súly minden példánya ugyanazokat a fájlbájtokat kapja. A repack és a GPU-feltöltés a bájtokat ugyanúgy kapja, csak memóriából.
- A naplóban típusonként látszik: `from memory by type`.
- Ugyanazzal a névvel más típusú vagy méretű példány saját olvasást kap. Ez nem várt eset, WARN-sor mondja ki darabszámmal és mérettel.
- **Kivétel nélkül a régi úton marad:** mmap, `--check-tensors` és a lusta (lazy) kontextusok. Ezt INFO-sor mondja ki.
- **Compat load op-os súlyok** (Ollama-formátumú gemma4, qwen3next, qwen3.5): a patch 005 a horgot az egyetlen olvasás helyére köti, így minden példány az átalakított bájtokat kapja. A régi úton csak az elsőként betöltött kapta meg.

**Várható hatás a NAS-on mért tételekre** (becslés a felmérés számaiból, coder / gpt-oss):

| Tétel | Eddig | Várhatóan |
|---|---|---|
| Fájlolvasás | 38,6 / 27,6 GiB | kb. 17,3 / 12,8 GiB, a fájlméret: dual-buffer + park mellett minden súlynak van host-példánya |
| `CPU_REPACK` második olvasása | kb. 9 s (coder) | elmarad |
| Repack | kb. 12 / 3,3 s, egy szálon | a szálak között elosztva, az olvasással párhuzamosan: várhatóan nem nyújtja a betöltést |
| Rögzített foglalás | kb. 10 / 6,8 s a betöltés előtt | a háttérben, az olvasással átfedve. A betöltés csak az első 4 GiB-os darabra vár (kb. 2,5 s), utána a kettő együtt halad: az idő kb. max(foglalás, olvasás) |
| Átfedés | nincs: a `data` a pufferidők összege | a pufferek `total` értéke átfed, a `data` a leghosszabb ág |

- **Összesen:** a coder súlyainak betöltése a foglalás, a kétszeri olvasás és a repack összegéből kb. a foglalás és az egyszeri olvasás közül a nagyobb, plusz 2–3 s lesz.
- **Nagyságrend:** ha az olvasás tempója a mért kb. 1,4 GiB/s, ez kb. 15 s a korábbi kb. 45–50 s helyett.
- A fit, a kontextus és a warmup nem változik.
- **A rögzített foglalás ideje magában nem csökkent:** a meghajtóban van, és a csökkentés módjai NAS-mérés nélkül nem igazolhatók (DECISIONS 148 (b)).

**RAM:**
- Dual-buffer + park mellett a csúcs nem nő: beolvasó puffer nem kell, a pufferek ugyanazok, csak más időpontban foglalódnak.
- Host-példány nélkül repackelt súlyoknál a beolvasó pufferek egyszerre legfeljebb 512 MiB-ot tartanak (vagy a legnagyobb ilyen súlyt).
- A tényleges csúcsot a `read buffers at most` mutatja.

**A NAS-mérés sorai:**
- **`load_tensors: load: single read (...)`:** az új út fut. Ha helyette `load: every instance from the file (<ok>)` jön, akkor a régi.
- **`load_tensors: load timing: <puffer> ... alloc X ms + Y ms bg, file read ... (… from the file, … from memory), set …, upload wait …, total …`:**
  - a `ROCm_Host` `+ Y ms bg` értéke a háttérben futott rögzítés;
  - a `CPU_REPACK` `from memory` értéke a memóriából készült repack, a `set` pedig a szálakon összegzett repackidő;
  - a `ROCm0` `upload wait` a DMA;
  - a `total` a puffer első és utolsó tenzora közti idő.
- **`load_tensors: load timing: <puffer> from memory by type: …`:** típusonként.
- **`load_tensors: load timing: placement and tensors …, buffer allocation … (+ … ms in the background, during the data), data … (… GiB from the file, read …; … GiB from memory, set … on N threads)`:** a `data` a fő szám.
- **`load_tensors: load: single read: … GiB from the file, … GiB made from memory (…), N read again, read buffers at most … MiB`:** a `read again` várhatóan 0.
- **WARN-ok, várhatóan nincsenek:**
  - `read from the file again`;
  - `was allocated as`: a rögzítés nem sikerült, lapozható memória lett.
- **A/B:** ugyanez `LLAMA_LOAD_ONCE=0`-val. A `load timing: load_tensors` és az Ollama `dualbuf: load timing` `load` értéke a két futásban.

## 6. A MoE-expertek használata

**Mit naplóz** (llama.cpp fork DECISIONS 68, Ollama DECISIONS 147; csak naplózás, alapból ki van kapcsolva):
- **Bekapcsolás:** `LLAMA_MOE_STATS=1` az Ollama környezetében. A runner a teljes környezetet örökli (`llm/llama_server.go`: `cmd.Env = os.Environ()`), így a llama-server is megkapja. A compose-fájl nem változott.
- **Mit számol:** minden MoE-réteg routerének választását (`ffn_moe_topk-<il>`), expertenként, külön a prompt-feldolgozásra és a generálásra.
- **A kérés végén:**
  - fázisonként és rétegenként egy sor: `moe_stats: slot N, task M: <prompt processing|generation>: layer L: T tokens, U/E experts used, top 10/20/30%: a/b/c% | n0 … n(E-1)`;
  - utána egy összesítő: a leggyakoribb 10/20/30% expertre eső rész rétegenkénti átlaga, minimuma és maximuma;
  - a második kérés óta a mintán kívüli találat is: `on the top 10/20/30% of the run before it`.
- **Mintán kívüli találat:** ennek a kérésnek a választásaiból mennyi esett volna az előző kérések együttes top-halmazára. Egy előre, rögzítve kiválasztott GPU-s halmazt ez minősít, nem a kérésen belüli top-rész.
- **Kis minta:** a kérésen belüli top-rész rövid kérésnél a véletlen miatt is magas. Például 8 token × 8 expert = 64 választás 32 expertre egyenletes eloszlásnál is jócskán 10% fölötti top-10%-ot ad.
- **Ára, ha be van kapcsolva:** az ütemező minden MoE-réteg után megáll és visszaolvas, ezért bekapcsolva sebességet nem mérünk.

**A modellek** (a GGUF-metaadatokból):

| | rétegek | expert / használt | egy expert (3 mátrix) | expert-súly tokenenként |
|---|---|---|---|---|
| qwen3-coder:30b (Q4_K_M) | 48 | 128 / 8 | 3 × 2048 × 768 ≈ 4,7 M paraméter, kb. 2,8 MiB | 384 választás, kb. 1,05 GiB |
| gpt-oss:20b (MXFP4) | 24 | 32 / 4 | 3 × 2880 × 2880 ≈ 24,9 M paraméter, kb. 13 MiB | 96 választás, kb. 1,25 GiB |

**A mostani elhelyezés:**
- A flex és a 3. zóna egész rétegeket tesz a GPU-ra vagy a CPU-ra.
- Ha az expert-súlyok b része van a GPU-n, a választások b része fut ott, mert a rétegek egyformák és a választás rétegenként mindig `n_expert_used`.
- A generálás CPU-része a CPU-n maradt expertek bájtjaival arányos, vagyis (1 − b)-vel.
- A coder rövid kontextusnál kb. a felét tartja GPU-n (b ≈ 0,5; 1. pont: 8,8 GiB CPU / 8,9 GiB GPU). Hosszú kontextusnál a flex-sáv lemegy, és b közel 0.

**Mit hozna a rétegen belüli megosztás** (ugyanannyi VRAM-mal):
- Ha minden réteg a saját leggyakoribb b részét tartja a GPU-n, a GPU-ra eső rész H(b) lesz: a mért mintán kívüli találat b-nél.
- A CPU-rész ekkor (1 − b)-ről (1 − H(b))-re csökken. A CPU-rész relatív csökkenése 1 − (1 − H)/(1 − b):

| b (a VRAM-ban lévő expert-rész) | H = b (egyenletes) | H = 1,5 b | H = 2 b |
|---|---|---|---|
| 0,1 | 0 | 5,6% | 11,1% |
| 0,2 | 0 | 12,5% | 25,0% |
| 0,3 | 0 | 21,4% | 42,9% |

- Ez a CPU-rész csökkenése, nem a teljes tokenidőé. A tokenidő azzal a résszel csökken, amennyit a CPU-s expertek adnak belőle (a generálás CPU-oldali része a split-profilból olvasható, fork DECISIONS 55).
- **A helyi minta nem a célmodell** (granite-3.1-1b-a400m, egyetlen 24 tokenes prompt és 8 token, CPU). A kérésen belül top 10/20/30% = 29/50/69% (generálás) és 22/39/57% (prompt), de ez a kis minta miatt magas. A mintán kívüli találatra nincs adat (a két kérés azonos volt). A qwen3 és a gpt-oss terhelés-kiegyenlítő veszteséggel tanult, ezért hosszú távon közel egyenletes eloszlás várható. Hogy egy beszélgetésen belül mennyire tér el ettől, azt csak a NAS-napló dönti el.

**Mi kellene hozzá** (nincs megvalósítva):

1. **Először a meglévő eszköz: az upstream MoE-cache** (`--moe-cache-mib`, `src/llama-moe-cache.cpp`, a b12177-ben benne van).
   - **Mit csinál:** a CPU-n lévő MoE-rétegek expertjeiből egy SLRU-gyorsítótárat tart a GPU-n. Kis batch-nél (generálás) a réteg a GPU-n fut, a hiányzó expertek a másolás-callbackben feltöltődnek. Nagy batch-nél kimarad, ott a dual-buffer / op offload marad.
   - **Előnye:** nincs rétegenkénti GPU↔CPU-váltás, és a halmaz magától követi a beszélgetést. Az Ollama ma nem adja át, a fork pedig csak részben kezeli: a park nélküle építi az ütemezőt, a move megtartja.
   - **Ára:**
     - Egy tévedés egy expert feltöltése PCIe-n (coder kb. 2,8 MiB, gpt-oss kb. 13 MiB). Ez lassabb, mint ha a CPU olvasná ugyanazt a RAM-ból.
     - A gyorsítótár csak h > 1 − BW_PCIe / BW_RAM találati arány fölött nyer. Ha a PCIe fele olyan gyors, mint a CPU RAM-olvasása, ez 50%.
     - A VRAM-ot a zónatervnek le kell foglalnia, ami a flex-sávtól veszi el.
   - **Mi kell a forkban:** a zónaterv számoljon a gyorsítótárral; a flex mozgás, a park, a demote és a move kezelje (mindent vagy semmit); az Ollama adja át a méretet (`dualbuf.yaml`). A találati arányt az upstream a kontextus végén naplózza (`llama_moe_cache: … hit rate`), ezt kérésenként kellene.
2. **Rögzített, betöltéskor választott meleg halmaz** (a mért eloszlásból):
   - **Az expertek átrendezése betöltéskor:**
     - A router súlyának (`ffn_gate_inp`) sorai, az expert-bias (`exp_probs_b`) és a három expert-tenzor (`ffn_up/gate/down_exps`, és ahol van, a bias) az expert-tengely mentén ugyanazzal a permutációval rendeződnek: elöl a meleg expertek.
     - A modell egyenértékű marad, a router már az új sorrendben ad azonosítót, újraszámozás nem kell.
     - A permutáció a mentett statisztikából jön, modellenként; az Ollamának kellene megőriznie.
   - **A tenzorok kettévágása:**
     - Minden expert-tenzor két tenzor lesz: [.., k] a GPU-n és [.., E − k] a CPU-n.
     - Ezek külön tenzorok, ezért a mai tenzoronkénti gépezet (park-másolat, `CPU_REPACK`, dual-buffer host-másolat) változatlanul viszi őket. RAM-ban nem lesz több példány, mint ma.
   - **Számolás:**
     - Rétegenként két `mul_mat_id`: a GPU-s a k alatti azonosítókkal, a CPU-s a k fölöttiekkel (eltolva), a két eredmény összege.
     - A `mul_mat_id`-nek ehhez ki kell hagynia a nem helyi azonosítókat. Ez új opció a CPU-, HIP- és Vulkan-kernelekben. A „nullás súllyal a szomszéd experten” kerülőút éppen a CPU-n számolna feleslegesen.
   - **Ütemező:**
     - Minden MoE-réteg GPU-n és CPU-n is fut. Ez rétegenként legalább két váltás: coder 96, gpt-oss 48 tokenenként; ma a CPU-rétegek egy tömbben vannak, kevés váltással.
     - Nyereség csak akkor marad, ha a két ág párhuzamosan fut: a bemenet host-másolata a GPU-ág előtt indul, a CPU-ág a GPU-ággal egy időben számol. Ez ütemező-munka, ma a splitek sorban futnak.
     - A váltásonkénti költséget a split-profil adja meg (fork DECISIONS 55).
   - **Zónák:** a flex egysége a réteg helyett a réteg meleg / hideg vágási pontja lenne. Hosszú kontextusnál előbb a hideg expertek mennek le, a meleg rész marad. Ez hozná a legtöbbet: a GPU-n maradó kevés hely a legtöbbet használt experteké.
   - **Prompt-feldolgozás:** nagy batch-nél szinte minden expert kell, ott a dual-buffer / op offload marad, a vágás nem számít.
   - **A halmaz cseréje** új permutációt jelent, vagyis újratöltést. A betöltések között a statisztika mentése és betöltése kell.

### Megvalósítva: expert-cache (DECISIONS 151–154, fork DECISIONS 72–75; alapból bekapcsolva)

A trace mérése (rétegen belüli melegség és ablakonkénti alkalmazkodás) alapján a fenti 1. és 2. pont helyett egy saját cache készült. A `mul_mat_id` kettévágása nem kell hozzá, mert az upstream CPU-kernel a -1 azonosítót kihagyja. A tenzorok átrendezése sem kell, mert a GPU-oldal slotokkal dolgozik.

- **Elhelyezés:** MoE-nél minden expert a RAM-ban (`CPU_REPACK` + rögzített dual-buffer másolat), a többi a GPU-n. A szabad VRAM a cache-é, rétegenként saját bankokkal; a rétegek slotszáma a számlálók szerint eltérhet.
- **Generálás** (legfeljebb 31 tokenes ubatch): rétegenként a cache-elt expertek a GPU-n, a többi a CPU-n, egyszerre. A split úton (alap) rétegenként egy GPU→CPU szinkron van. A stream úton (`LLAMA_EXPERT_CACHE_EXEC=stream`, DECISIONS 154–155) a GPU a tokent egy splitben futtatja: a CPU-oldal bemeneteit host-memóriába írja, a cache segédszála (saját szálkészlettel) számol, a GPU a saját sorában, egyetlen alvó munkacsoporttal vár az eredményre (host-szinkron és split nélkül; ha minden választás cache-elt, nem vár).
- **Prefill:** a régi dual-buffer út; a cache-elt experteket a bankokból olvassa, csak a többit tölti fel.
- **Számítási puffer:** generáláskor csak kis batchekre, a felszabaduló hely a cache-é; a következő prompt előtt visszakerül.
- **Tartalom:** felejtő számlálók; ablakonként legfeljebb néhány csere rétegenként, a feltöltés külön stream-en. A statisztika modellenként fájlba mentődik, és betöltéskor ebből indul a cache.
- **Méret:** a zónák kerete szerint. A flex sáv szerepét átveszi: a K/V-nek és más futóknak először a cache enged; park elengedi, unpark visszatölti.

**Környezeti változók** (a konténer környezetéből a futóig mennek):

| Változó | Alap | Jelentés |
|---|---|---|
| `LLAMA_EXPERT_CACHE` | be | `0`: a régi, egész-réteges elhelyezés (A/B) |
| `LLAMA_EXPERT_CACHE_ADAPT` | `1` | `0`: nincs csere, a betöltött profil fix halmaz (A/B) |
| `LLAMA_EXPERT_CACHE_WINDOW` | `32` | generált tokenek ablakonként |
| `LLAMA_EXPERT_CACHE_DECAY` | `0.5` | a számlálók szorzója ablakonként (1: nincs felejtés) |
| `LLAMA_EXPERT_CACHE_SWAPS` | `2` | csere rétegenként és ablakonként |
| `LLAMA_EXPERT_CACHE_DIR` | Ollama: `<OLLAMA_MODELS>/expert-stats` | a statisztika helye (`<modellazonosító>.expert-stats`) |
| `LLAMA_EXPERT_CACHE_SAVE_S` | `300` | mentés legfeljebb ennyi másodpercenként generálás közben (park és leállás mindig) |
| `LLAMA_EXPERT_CACHE_MAX_MIB` | nincs | a cache felső korlátja |
| `LLAMA_EXPERT_CACHE_STEP_MIB` | `256` | hiszterézis: a cache csak két lépésnyi helyre nő és egyet szabadon hagy, a zsugorítás legalább egy lépés |
| `LLAMA_EXPERT_CACHE_TIMING` | `8` | a kérés első generált tokenje és minden N. ablakban egy token rétegenként időzítve (a két oldal egymás után) |
| `LLAMA_EXPERT_CACHE_LOG` | `1` | ablaksor minden N. ablakban (`0`: nincs) |
| `LLAMA_EXPERT_CACHE_COPY_STREAM` | `1` | `0`: a cserék feltöltése a compute stream-en |
| `LLAMA_EXPERT_CACHE_OVERLAP` | `1` | `0`: a GPU-oldal a routerrel egy splitben, a CPU-oldal utána (MoE-rétegenként egy split kevesebb, átfedés nélkül) |
| `LLAMA_EXPERT_CACHE_PREFILL` | `0` | `1`: a prompt nagy batch-ei a vegyes úton, ha a várt találat elég (a mérés szerint lassabb) |
| `LLAMA_EXPERT_CACHE_PREFILL_MIN_HIT` | `0.8` | a prompt nagy batch-ei a vegyes úton, ha a számlálók szerint várt találat legalább ennyi |
| `LLAMA_EXPERT_CACHE_CPU_THREADS` | `0` | a CPU-oldal szálai generáláskor (0: a kontextus szálai; a stream úton a segédszál saját készlete) |
| `LLAMA_EXPERT_CACHE_EXEC` | `split` | `stream`: a GPU egy folyamban számol, a CPU-oldal a segédszálon (mérésre) |
| `LLAMA_EXPERT_CACHE_RESERVE_MIB` | `0` | ennyi VRAM-ot a cache a zónák margóján (fit-cél) felül szabadon hagy a kártya többi felhasználójának; multimodel-konfigban: a GPU-eszköz `cache_reserve_mib` mezője |
| `LLAMA_EXPERT_CACHE_PROMPT_BANKS` | `1` | `0`: a prompt régi útja a cache-elt experteket a feltöltésbe másolja (A/B) |
| `LLAMA_EXPERT_CACHE_GEN_BUFFER` | `1` | `0`: generáláskor is a prompt nagy számítási puffere |
| `GGML_HOST_XCHG_TIMEOUT_MS` | `5000` | a GPU várakozásának korlátja a stream úton (lejártakor hibanapló és a split út) |

**Tartalék, átméretezések** (DECISIONS 155): a keret sora `zones: device memory budget … (free …, margin …; the expert cache leaves R MiB more free)`; a kérés összesítője után `resizes: N in t ms, U MiB uploaded; R MiB left free for other users of the device`. A prompt alatti zsugorítás egész rétegeket ad le: `resize: expert cache: … L layers dropped whole, 0 MiB uploaded, …`. A stream út segédszála: `the stream path's helper computes with N threads (a pool of its own)`.

**Naplósorok** (`docker logs`, a llama-server sorai):
- `expert cache: N of M MoE layers, E experts each, X MiB per expert, all experts Y MiB; window ..., decay ..., swaps per layer and window, adapt on|off, swaps on a copy stream|on the compute stream; statistics <fájl> (loaded, W windows | none yet)`: induláskor;
- `resize: expert cache: <ok>: A -> B MiB (target T MiB), S slots (kmin..kmax per layer), L layers reallocated, U MiB uploaded, C MiB copied on the device, t ms`: méretváltozáskor (ok: `the budget allows`, `the KV or another allocation needs room`, `the free device memory`, `requested`);
- `close_window: expert cache: window N (T tokens): hit X% (layers a% at L1 .. b% at L2), S swaps (M MiB) queued, cache C MiB`: ablakonként;
- `expert_cache: slot S, task T: layer L: k slots, hit X% of N, S swaps (M MiB), per token: CPU a ms, device b ms, sync c ms (n timed), CPU side with no expert to compute d ms`: kérésenként, rétegenként; utána `... summary: ...`, az időkkel összesítve, a token gráfjának splitszámával és az átfedett párokkal, és a CPU-oldal üresjárati költségével (`a CPU side with no expert to compute: x ms per layer`);
- `zones_state (...)`: benne `expert cache C MiB (S slots of L layers)`;
- `save: expert cache: statistics saved (periodic|park|exit): <fájl>`; leálláskor `expert cache: N windows, hit X% of M selections, S swaps`;
- WARN: `layer L is not cached (...)`, `layer L runs the old way (...)`, `the scheduler did not overlap the device and the CPU side` (mérő módban, eval callbackkel várható).

**A CPU-oldal kihagyása és a token bontása** (DECISIONS 153): ha egy rétegben minden választás cache-elt, a CPU-oldal nem fut (a kérés összesítője: `the CPU side skipped in x% of the mixed layer tokens`); a teljesen cache-elt réteg tisztán a GPU-n fut. A következő sor egy tokent splitenként mérve bont: `a token, every split on its own: T ms = the MoE pairs … + the device splits outside the pairs … in N splits (… per split) + their input copies … + CPU splits outside the pairs … + the rest …; S splits, P pairs; an overlapped token: W ms`. A prompt nagy batch-ei 80% várt találat fölött a vegyes úton mennek (`update_prefill: … the prompt's large batches take the mixed path …`), az összesítő a prompt találati arányát is mutatja.

**Váltások és szinkronok tokenenként** (DECISIONS 152): a vegyes úton MoE-rétegenként három split (GPU: attention, router, keresések; CPU: a nem cache-elt expertek; GPU: a cache-elt expertek, majd az összeg a következő réteggel), egy GPU→CPU várakozás (a CPU-oldal bemenetei egyszerre), egy CPU-gráf-indítás és egy aszinkron feltöltés. A qwen3-coder 48 MoE-rétegével ez tokenenként kb. 145 split és 48 várakozás; az egész-réteges elhelyezésnél tokenenként néhány split és várakozás (a CPU-rétegek egy tömbben). Magas találati aránynál a rétegenkénti fix költség (várakozás, szálindítás, barrierek) dönti el a sebességet, nem a sávszélesség: ezt a rétegenkénti `sync` és a `CPU side with no expert to compute` idő mutatja.

**Stream út, prompt, puffer, op-számok** (DECISIONS 154): az összesítő `generation on the stream|split path (<ok>)`, `the helper x ms per token on the CPU`, és a prompt két része: `N tokens on the old path (op offload; the cached experts read from the banks, the others uploaded)`, `M tokens on the mixed path (...)`. Kérésenként `llama_context: ... the prompt's op offload: X MiB of experts uploaded, Y MiB copied on the device, N id readbacks (t ms)` és `llama_context: ... a token: S splits, D device ops, C CPU ops; the device ran O ops in L host launches (G graph launches, A ops launched alone)`. A régi elhelyezésben (`LLAMA_EXPERT_CACHE=0`) is: `llama_context: ... a token, every split on its own: ...`. A generálás kis puffere: `ecache_compute_mode: ... the compute buffer for batches of up to 31 tokens only`, `zones: compute buffer A -> B MiB`, `resize: expert cache: the generation's compute buffer is smaller: X -> Y MiB`.

**Mérőeszközök az image-ben:** `docker exec <CONTAINER> /usr/lib/ollama/dualbuf-test/llama-bench.sh -m <MODEL.gguf> -p 512 -n 64` (a modell blobja az `<OLLAMA_MODELS>/blobs` alatt); `docker exec <CONTAINER> /usr/lib/ollama/dualbuf-test/rocprofv3.sh --kernel-trace --stats --output-format csv -d /tmp/prof -- /usr/lib/ollama/dualbuf-test/llama-bench.sh -m <MODEL.gguf> -p 0 -n 32` (kernelenkénti idők és darabszámok). A `llama-bench.sh` a runner ROCm-környezetével fut (`ollama dualbuf-rocm-env`: a config kártyánkénti gfx-felülírása), és leáll, ha nem lát ROCm-eszközt; `LLAMA_BENCH_EXPERT_CACHE=1`-gyel az expert cache útját méri. A profil (DECISIONS 156): `profile.sh -m <MODEL.gguf>` (egy generált token és egy prompt műveletenként, splitenként, és a rocprofv3 kernel-kategóriái), az alkalmazásban `LLAMA_OP_PROFILE=gen,prompt`; a GPU-s smoke-teszt `smoke-gpu.sh -m <MODEL.gguf>`.

**A trace mellette** (`LLAMA_MOE_TRACE`): a `placement` sor `expert_cache` (`bytes`, `slots`) és MoE-rétegenként `cache` (a cache-elt expertek) mezőt kap. Átméretezés és csere után `reason: "cache"`-szel újra íródik, így a `phase` és `window` sorok `placements`-e a cache tartalmát is megadja. Mérő módban (eval callback) a két oldal nem fut párhuzamosan, a sebesség ekkor sem a szokásos.

**Döntési szabály a NAS-naplóból** (a NAS-tesztet nem ez a munka írja):
- **Hogyan:** egy munkamenet `LLAMA_MOE_STATS=1`-gyel, több kéréssel a coderen és a gpt-oss-on, majd `grep "moe_stats: .*summary"`.
- **Mit kell nézni:** az `on the top 10/20/30% of the run before it` értékét, a generálásban.
- **Ha közel 10/20/30%:** az eloszlás a kéréseken át egyenletes, a rögzített meleg halmaz nem hoz semmit. A MoE-cache csak akkor, ha a kérésen belüli top-rész nagy (a beszélgetésen belül van melegség), és a találati arány a fenti küszöb fölött van.
- **Ha jóval fölötte** (például 10%-nál legalább 20%): a fenti táblázat szerint a CPU-rész 11–25%-kal csökkenhet. Először a MoE-cache-t érdemes kipróbálni, mert csak egy kapcsoló és a zónaterv; a 2. pont csak utána.
- **Bármelyik b-re:** a rétegsorok expertenkénti számaiból tetszőleges b-re kiszámolható a H(b).

### Nyers adatok fájlba (DECISIONS 149 és 150, fork DECISIONS 70 és 71; mérő mód, alapból ki van kapcsolva)

- **Bekapcsolás:** `LLAMA_MOE_TRACE=<fájl>` a konténer környezetében; a fájl a konténerben írható helyen legyen (például egy kötet alatt). Üres vagy `0`: ki. `LLAMA_MOE_TRACE_WINDOW=<tokenek>` a generálási ablakok mérete (alapból 32, `0`: nincs ablaksor). Mellette a `LLAMA_MOE_STATS=1` is mehet, az összesítője változatlan.
- **Formátum:** JSON lines (`"v":1`), hozzáfűzve. Minden sorban: `type`, `t` (unix ms), `pid` (a runner folyamata), `ctx` (a folyamaton belüli kontextus-sorszám).
- **`placement` sor** (a betöltés után; park, unpark, move után; és ha egy ubatch előtt az elhelyezés változott; csak ha eltér az előzőtől):
  - `seq` (folyamatonként növő sorszám), `reason` (`load`, `park`, `unpark`, `move`, `change`, `parked`), `parked`;
  - `model`: `id` (16 hex jegy, a név, arch, leírás, paraméterszám és méret hash-e: újratöltés után ugyanaz), `name` (`general.name`), `arch`, `desc`, `params`, `bytes`;
  - `n_layer`, `n_expert`, `n_expert_used`, `moe_layers`; `other` (a rétegeken kívüli tenzorok: `bytes`, `on`, `buft`);
  - `layers[]`, rétegenként: `il`, `moe`, `n_used`, `exps_on` (`gpu`, `cpu`, `mixed`), `exps_buft` (puffertípusok, pl. `ROCm0`, `CPU_REPACK`, `ROCm_Host` parkolva), `host_copy` (az eredeti formátumú host-másolatok puffertípusai: dual-buffer, levett flex-réteg), `flex` (`layer`, `exps`, `none`), `n_expert`, `expert_bytes` (egy expert mindhárom mátrixa), `exps_bytes`, `rest_on`, `rest_buft`, `rest_bytes` (a réteg többi része: attention, normák, router, shared expert).
  - A `cpu` minden host-oldali puffert jelent (sima, rögzített, repackelt); a pontos fajtát a `*_buft` mondja meg.
- **`phase` sor** (kérésenként és fázisonként egy; a szerver a kérés végén írja):
  - `model` (az `id`), `slot`, `task` (`-1`: a warmup, kihagyandó), `phase` (`prompt` vagy `generation`), `tokens`;
  - `placements`: a fázis alatt érvényes `placement` sorok `seq` értékei (ugyanabból a `pid`-ből és `ctx`-ből); egynél több, ha a kérés közben változott;
  - `layers` (a MoE-rétegek indexei), `layer_tokens` (rétegenként a routolt tokenek), `n_used` (rétegenként a tokenenkénti expertszám), `sel` (rétegenként `n_expert` szám: hányszor választották az adott expertet).
  - Rétegenként `sum(sel[i]) = layer_tokens[i] × n_used[i]`.
- **`window` sor** (DECISIONS 150, fork DECISIONS 71): a generálás időbeli bontása, `LLAMA_MOE_TRACE_WINDOW` tokenes ablakokban (alapból 32; `0`: nincs ablaksor).
  - Ugyanaz, mint a `generation` `phase` sor (`model`, `slot`, `task`, `phase` = `generation`, `tokens`, `placements`, `layers`, `layer_tokens`, `n_used`, `sel`), és még:
    - `window`: az ablak sorszáma a kérésen belül, 0-tól;
    - `size`: a beállított ablakméret;
    - `t0` és `t`: az ablak első és utolsó generálási ubatch-ének ideje (unix ms).
  - Az utolsó ablak csonka, a `tokens` mindig a tényleges szám. Párhuzamos slotoknál egy ablak a méretnél valamivel több tokent is tartalmazhat.
  - Egy kérés ablaksorai a kérés `phase` sorai előtt íródnak, mert a slot és a task csak a kérés végén ismert.
  - Rétegenként és expertenként egy kérés ablakainak `sel`-összege a `generation` `phase` sor `sel`-je, a `layer_tokens` összege annak `layer_tokens`-e.
  - Többletköltség nincs: a számokat ugyanaz az olvasás adja, mint a `phase` sorét, szinkron nem jön hozzá.
- **Példa** (a teszt kis modelljéből, 2 réteg, 8 expert, 2 használt; a valódi soroknál a `sel` rétegenként 128 vagy 32 szám):

```json
{"type":"phase","v":1,"t":1797443237852,"pid":1484,"ctx":1,"model":"7f5e277c3cbea28a","slot":0,"task":1,"phase":"prompt","tokens":9,"placements":[1],"layers":[0,1],"layer_tokens":[9,1],"n_used":[2,2],"sel":[[0,1,4,6,1,0,6,0],[0,1,0,0,0,0,0,1]]}
```

```json
{"type":"window","v":1,"t":1797452393387,"t0":1797452393387,"pid":30340,"ctx":1,"model":"7f5e277c3cbea28a","slot":0,"task":1,"phase":"generation","window":0,"size":32,"tokens":3,"placements":[1],"layers":[0,1],"layer_tokens":[3,3],"n_used":[2,2],"sel":[[2,1,1,0,1,0,0,1],[1,0,0,2,1,0,2,0]]}
```

- **Méret:** egy coder-sor (48 réteg × 128 szám) kb. 15–25 kB, egy kérés két sor; egy `placement` sor kb. 10–15 kB.

**Mit kell tudni az elemzéshez:**
- **Összekötés:** a `phase` sort a `placement` sorhoz a (`pid`, `ctx`, `placements`) köti; a modellt az `id` azonosítja, újratöltés után is (új `pid`). A `task` -1 a warmup.
- **A prompt utolsó rétege** csak a kimeneti tokenekre fut (általában 1), ezért ott a `layer_tokens` kisebb. Rétegenként a `layer_tokens`-szel kell normálni, nem a `tokens`-szel.
- **Fázis:** generálás az az ubatch, amelyben szekvenciánként egy token van; a spekulatív ellenőrzés (több vázlattoken) promptnak számít. A GPU-n tartás kérdése főleg a generálásra érdekes; a prompt-feldolgozást a dual-buffer op offloadja amúgy is a GPU-n végzi.
- **A mostani GPU-rész:** egy réteg expertjei a `placement` szerint vagy a GPU-n vannak, vagy nem (`mixed` csak átmenetben). Egy kérés generálásának GPU-n futó része = a `gpu` rétegek `sel` összege / az összes `sel`.
- **Meleg halmaz kiértékelése:** rétegenként a korábbi kérések (`sel` összege) top-k expertje legyen a halmaz, és a későbbi kérések `sel`-jéből mért találati arány a mintán kívüli H. A VRAM-igény rétegenként k × `expert_bytes`; ezt a flex-sávban tartott egész rétegekkel (`exps_bytes`) kell összevetni ugyanannyi VRAM mellett. A kérésen belüli top-rész kis mintán felfelé torzít (lásd fent).
- **Párhuzamos slotok:** egy ubatch több slot tokenjeit is viheti; a számok ilyenkor annak a slotnak a sorába kerülnek, amelyik előbb zárja a kérését. Az Ollama alapból egy slotot használ.
- **Ablakonként alkalmazkodó cache szimulálása** (`window` sorok):
  - egy kérés ablakai a (`pid`, `ctx`, `task`) szerint, a `window` sorrendjében adják a generálás időbeli menetét;
  - egy N tokenenként cserélő cache-nél az i. ablakban a GPU-n lévő halmaz az előző ablak(ok) top-k-ja, a találat az i. ablak `sel`-jéből mérhető;
  - egy felejtő számlálós cache-nél a számláló ablakonként szorzódik egy csillapítással, majd hozzáadódik az ablak `sel`-je;
  - a csere ára ablakonként a lecserélt expertek száma × `expert_bytes`; a `t0`–`t` különbség az ablak generálási ideje (mérő módban, tehát lassítva).
  - Az ablakméretnél finomabb bontás nem állítható elő utólag; kisebb `LLAMA_MOE_TRACE_WINDOW` több sort ad (egy coder-sor kb. 15–25 kB).
- **Mérő mód:** bekapcsolva a sebesség nem a szokásos (rétegenként szinkron), ilyenkor a sebességet nem mérjük.
