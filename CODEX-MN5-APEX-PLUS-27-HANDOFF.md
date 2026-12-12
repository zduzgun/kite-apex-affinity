# Codex Devir Belgesi · MN5 `SPBENCH-52` (`1.718` Çift) `27` Eksik `Apex+` Kaydının `v2.1.0` İle Tamamlanması

**Tarih:** 12.12.2026 17:40 TSİ  
**Kaynak Çalışma Alanı (yerinde güncel):** `D:\BULUT_DEPO\PROJE\2026\DOCKING_ALGORITHM_PROJECT\KITE_project\KITE3_PRODUCT\work\kite-three-prototypes-20261211\`  
**Temiz Git Teslim Paketi (`v2.1.0`, commit `42a6ef75`):** `...\kite-three-prototypes-20261211\DELIVERY-V2-1-20261212\repo\`  
**MN5 Hedef Kampanya Klasörü (salt-okunur incelendi, dokunulmadı):** `D:\BULUT_DEPO\PROJE\2026\DOCKING_ALGORITHM_PROJECT\KITE_MAKALE_YENIDEN_URETIM_20261205\AUDIT\MN5-KITE-1718-20261212\`

---

## 1. MN5 `eksikler.csv` (`27 / 27` `Apex+` Vakası) Kök Neden Eşleşmesi

`AUDIT/MN5-KITE-1718-20261212/eksikler.csv` içindeki `kite-apex-plus-aff` kaynaklı **`27` eksik kaydın tamamı (`%100,0`: `7 Ki + 20 Kd`)** tek bir hata kodundan kaynaklanmaktadır: **`kite2_no_valid_poses`** (`S0144/4GJ2`: `1`, `S0198/4K77`: `1`, `S0280/4UG2`: `3`, `S0314/5HZN`: `1`, `S0450/8GXP`: `7`, `S0558/5U46`: `2` [`P010198`, `P010213`], `S0600/7JU5`: `12`).

- **Eski davranış (`v2.0`):** `crates/kite-apex-dock-core/src/dock.rs:699` üzerindeki `ensure_nonempty_engine("kite2", &ext.poses)?` çağrısı, `kite2` 10 difüzyon örneğinin tamamını R/S + E/Z + kovalent bağ uzunluğu kontrolünde elediğinde (`n_valid = 0`), daha önce tamamlanmış olan 4 fiziksel motorun (`kite3 + qvina2 + gnina + kite_ga`) ~`96` geçerli pozunu çöpe atarak koşuyu hata koduyla sonlandırıyordu. Ayrıca `2F1G` `P002813` üzerinde yakaladığımız üzere tek bir difüzyon pozundaki `180°` doğrusal `C—NH—C` açısı `cannot place hydrogen on atom` hatasıyla CNN puanlamasını `%66`'da durdurabiliyordu.
- **Yeni davranış (`v2.1.0`, yerinde aktif ve RTX 4070 üzerinde canlı doğrulandı):**
  1. `raw::validate_pose_molblock`: Her `kite2` pozu havuza girmeden önce tek tek GNINA hidrojenleme/atom-tiplendirme süzgecinden geçer; hatalı tekil poz elenirken kalan geçerli `kite2` pozları korunur (`P002813`: `10` ham pozdan yalnız `1` tanesi elendi, **`9` geçerli `kite2` pozu kurtarıldı**).
  2. `0/10` geçerli `kite2` pozunda esnek yedekleme: `accepted_count == 0` ve `!pool.is_empty()` olduğunda koşu kesilmez; 4 fiziksel motorun poz havuzuyla tamamlanır ve `run.json` altında **`search_budget.kite2.fallback_to_physical_pool = true`** (`pose_count = 0`) olarak şeffaf biçimde işaretlenir. MN5 `eksikler.csv` listesindeki **`P010198` ve `P010213` yerelde doğrudan test edilmiş ve `Çıkış 0` ile geçmiştir.**
  3. Simetrik `Çift-Kapılı Hibrit v2` (`CNNscore ≥ 0,50`): Tek eşik (`0,50`) hem `qvina2 #1` hem `kite2 #1` adaylarını kapılar (`physical_anchor.kite2_gate_passed`). `kite-affinity` ve `kite-apex-aff` (`4-Motor Apex`) skor/poz çıktıları **bit-birebir değişmezdir**.

---

## 2. `build.sh` ve `worker.py` Uyumluluk Garantisi (`%100` Doğrulandı)

- **`build.sh` uyumu:** `kite-three-prototypes-20261211/` içindeki `Cargo.toml`, `Cargo.lock`, `.cargo`, `assets`, `crates`, `vendor` ve `build_and_verify_linux_q8.sh` yerinde güncellenmiştir. `MN5-KITE-1718-20261212/build.sh` olduğu gibi çalıştırıldığında `x86_64-linux-gnu.2.28` (`GLIBC_2.28`, RHEL8/MN5 uyumlu) ikilileri üretir (`14/14` birim testi: `-p kite-affinity-core -p kite-apex-dock-core --lib`).
  - *(Not: Yerel `dist/linux/kite-apex-plus-aff` [`558,521 MB`, `sha256: b04d4edcdde331cd6d69947eb3f192f2b963a4718c0c6f3bb039d6a480a536de`] `gnu.2.35` hedefli WSL2 derlemesidir; MN5 `GLIBC_2.28` düğümleri için her zamanki gibi `build.sh` içindeki `sed 's/gnu\.2\.35/gnu.2.28/'` derlemesi kullanılmalıdır.)*
- **`worker.py` `check()` uyumu:** `worker.py` satır `18..41` içindeki tüm `assert` ifadeleri (`len(r['engines_executed']) == 5`, `'kite2' in r['engines_executed']`, `poses_source_file == 'hybrid_candidates.sdf'`, `gate == anchor_gate_passed`, `not gate -> u == max(ranking_score)`) hem `P002813` (`9/10` kurtarma) hem `P010198` (`0/10` fiziksel yedekleme) çıktıları üzerinde otomatik betikle test edilmiş ve **`%100` sıfır değişiklikle geçtiği** doğrulanmıştır.

---

## 3. MN5 İçin İki Temiz Uygulama Seçeneği

1. **Seçenek A — Yalnız `27` Eksik `Apex+` Kaydının Cerrahi Tamamlanması (~3–4 dk, 1× H100):**
   - `build.sh` ile güncel `kite-apex-plus-aff` derlenip `binaries.sha256` güncellenir.
   - `DELIVERY-V2-1-20261212/eksikler_27_apex_plus_ids.txt` içindeki `27` vaka kimliği `worker.py` ile koşulur (`worker.py` satır 47 `if dst.is_file(): return True` sayesinde mevcut `1.691` `results/kite-apex-plus-aff/*.tgz` arşivine dokunulmaz).
   - Sonuç: `Apex+` kapsamı **`1.691 / 1.718 → 1.718 / 1.718` (`%100`)** olur; `27` vakanın `run.json` kaydında `fallback_to_physical_pool: true` açıkça yer alır.
2. **Seçenek B — Tam `1.718` Çift `Apex+` `v2.1` (`Çift-Kapılı`) Yenilemesi (~25 dk, 48× H100):**
   - Simetrik `CNN(kite2#1) ≥ 0,50` kapısının (`1AZM` tipi doğrudan metal-koordinasyonlu serilerde düşük CNN'li difüzyon gürültüsünü süzüp `4-Ki` `85` çiftte `W_ρ = +0,2387 → +0,2590` artış sağlayan kuralın) tüm `52` seride homojen aktif olması istenirse `results/kite-apex-plus-aff/` yeni bir alt klasöre yedeklenip yalnız `k=2` (`kite-apex-plus-aff`) tüm `1.718` çiftte koşulabilir (`kite-affinity` `1.694` ve `kite-apex-aff` `1.718` çıktıları `v2.0 == v2.1` özdeş olduğundan yeniden koşulmalarına gerek yoktur).

---

## 4. Teslim Paketi Dosya Özeti (`DELIVERY-V2-1-20261212/`)

- `repo/` — Temiz `git` deposu (`branch: main`, `commit: 42a6ef75606c9bc6635d5c4b990fafc2cfda87e2`, `tag: v2.1.0`, `204` kaynak dosya, `git status` temiz; istenen uzak depoya doğrudan `git remote add origin <URL> && git push -u origin main --tags` ile gönderilmeye hazır).
- `source_v2_1.tgz` (`12,89 MB`) & `source_v2_1.sha256` — Tekrarlanabilir kaynak arşivi ve dosya bazlı SHA-256 listesi.
- `eksikler_27_apex_plus_ids.txt` — MN5'te tamamlanacak `27` `Apex+` vaka kimliği.
- `RELEASE-NOTES-V2.1.md` — `v2.1.0` teknik sürüm notları ve `6` Windows/Linux ikili SHA-256 tablosu.
