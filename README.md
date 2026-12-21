# Real-Time Chess Engine Overlay (Windows)

Aplikasi desktop Windows berbasis Python untuk membaca papan catur 2D offline secara real-time, menganalisis posisi menggunakan **Stockfish** (`UCI_ShowWDL` + sistem klasifikasi 2 lapis berbasis *Expected Points*), dan menggambar panah rekomendasi serta badge persentase langsung di atas papan game secara **transparan, click-through, dan bebas feedback loop capture**.

---

## Struktur Proyek

```text
real time chess/
├── Real-Time Chess Overlay.lnk  # Shortcut siap double-click tanpa terminal (pythonw.exe)
├── assets/chess_overlay.ico     # Ikon aplikasi multi-resolusi (16px-256px)
├── main.py              # Entry point, global hotkey (F2-F6), logging & koordinasi UI/thread
├── calibration.py       # UI kalibrasi kotak 8x8 (drag/resize), auto-capture template, config I/O & DPI
├── vision.py            # Grid 8x8, frame diffing + debounce 200 ms, template matching & python-chess tracker
├── engine_analyzer.py   # Integrasi Stockfish UCI_ShowWDL, analisis 2 tahap & klasifikasi 2 lapis
├── overlay_ui.py        # Overlay transparan click-through PySide6, WDA_EXCLUDEFROMCAPTURE, panah & badge
├── worker.py            # QThread VisionWorker & AnalysisWorker dengan Signal & pembatalan Stage 2
├── config.json          # Konfigurasi path Stockfish, koordinat fisik papan, mode, & parameter engine
├── requirements.txt     # Daftar dependensi Python
├── templates/           # Auto-dibuat saat kalibrasi (12 bidak + 2 petak kosong + varian warna petak)
└── README.md
```

---

## Persyaratan & Instalasi

1. **Python 3.10+** (Windows 64-bit).
2. **Stockfish Binary Lokal (`.exe`)** — default sudah diarahkan ke `stockfish-windows-x86-64-universal/stockfish/stockfish-windows-x86-64-universal.exe` di `config.json`. Jika file belum ada atau ingin memakai binary lain, aplikasi akan otomatis membuka *file picker* saat pertama kali dijalankan.
3. Instal seluruh dependensi Python:

```powershell
pip install -r requirements.txt
```

---

## Cara Menjalankan & Kalibrasi Awal

1. Buka game catur 2D offline Anda (misal: **Lucas Chess**, **Arena Chess GUI**, **Cute Chess**, dll.) dan tampilkan papan pada **posisi awal standar catur** (*starting position*).
2. **Jalankan aplikasi tanpa terminal**:
   - Cukup **double-click** shortcut **`Real-Time Chess Overlay.lnk`** di folder proyek *(bisa juga disalin ke Desktop atau di-pin ke Start Menu / Taskbar)*.
   - Atau jika ingin lewat terminal untuk debugging:
     ```powershell
     python main.py
     ```
   - Log kesalahan saat berjalan tanpa terminal otomatis disimpan ke `overlay.log`.

3. Pada pemakaian pertama (atau kapan saja dengan menekan **`F4`**):
   - Jendela kalibrasi transparan akan muncul.
   - **Seret kotak dan sudutnya** hingga garis grid `8×8` menyelimuti tepat 64 petak papan game. *(Gunakan tombol panah untuk geser 1 px dan `Ctrl + Panah` untuk ubah ukuran 1 px).*
   - Pastikan orientasi (**Putih di Bawah** / **Hitam di Bawah**) sesuai dengan papan game dan opsi **Auto-capture template** tercentang.
   - Tekan **`Enter`** (atau klik **Simpan & Capture**). Aplikasi otomatis memotong dan menyimpan 12 template bidak (`wP`–`bK`) & 2 petak kosong (`empty_light`, `empty_dark`) ke folder `templates/` serta menyimpan koordinat fisik ke `config.json`.

---

## Kontrol (Global Hotkey & Mini Control Bar)

Seluruh kontrol tersedia lewat tombol global **maupun** mini floating control bar di atas papan:

| Tombol | Fungsi |
|---|---|
| **`F2`** | Balik orientasi papan (**Putih di bawah** / **Hitam di bawah**). |
| **`F3`** | Ganti mode antara **Live Advisor** (panah proaktif saat giliran kita) dan **Live Coach** (papan bersih saat giliran kita, lalu tampilkan badge penilaian & panah koreksi setelah kita melangkah). |
| **`F4`** | Kalibrasi ulang area papan 8×8 & auto-capture ulang template bidak. |
| **`F5`** | Reset state permainan (`python-chess`) ke posisi awal baru. |
| **`F6`** | Pause / sembunyikan overlay sementara (engine tetap siaga). |
| **`F8`** | **Matikan engine Stockfish & keluar** sepenuhnya dari aplikasi (juga tersedia via tombol **`✕ Keluar`** di control bar atau klik kanan ikon **System Tray** di pojok kanan bawah Windows). |

---

## Ringkasan Warna Panah & Klasifikasi (9 Kategori)

Setiap panah & badge otomatis diberi warna, ikon lingkaran, dan label Bahasa Indonesia sesuai klasifikasi langkah (tekan tombol **`Warna`** pada control bar kapan saja untuk membuka legenda):

| Klasifikasi | Simbol | Warna Panah & Badge | Keterangan |
|---|---|---|---|
| **Brilian** | `!!` | **Cyan / Teal Terang** | Pengorbanan tepat (`ep_loss <= 2%`) |
| **Bagus** *(Great)* | `!` | **Biru** | Satu-satunya langkah unggul jauh (`>= 18%` di atas #2) |
| **Terbaik** *(Best)* | `★` | **Hijau Tua** | Langkah terbaik engine (`0%` loss) |
| **Sangat Baik** *(Excellent)* | `✓` | **Hijau Muda** | Hampir setara terbaik (`<= 2%` loss) |
| **Baik** *(Good)* | `●` | **Hijau Sage** | Langkah solid (`<= 5%` loss) |
| **Tricky** | `!?` | **Ungu** | Langkah jebakan (muncul progresif pada Tahap 2) |
| **Kurang Akurat** *(Inaccuracy)* | `?!` | **Kuning** | Penurunan `<= 10%` |
| **Kesalahan** *(Mistake)* | `?` | **Oranye** | Penurunan `<= 20%` |
| **Blunder** | `??` | **Merah** | Penurunan `> 20%` |

- **Panah Kuda**: Otomatis menggambar jalur siku huruf **"L"** (2 petak lalu belok 1 petak dengan lengkungan halus `quadTo`).
- **Kontras Tinggi**: Setiap panah dilengkapi *outer rim* gelap halus agar panah hijau/kuning tetap jelas di atas papan hijau maupun terang.
- **Badge Pil**: Pil gelap semi-transparan (`rgba(22,24,30,232)`) dengan ikon lingkaran berwarna + teks persentase & label (contoh: `79% Brilian`, `84% Bagus`, `53% Terbaik`, `51% Sangat Baik`, `68% Tricky`, `12% Blunder`), di-*clamp* agar tidak terpotong di tepi papan.

---

## Tips Pemakaian di Game Catur Offline

- Jika tema papan/bidak diganti di dalam game, cukup tekan **`F4`** pada posisi awal standar agar template otomatis terbarui.
- Jika Anda memindahkan atau mengubah ukuran jendela game, tekan **`F4`** untuk menyesuaikan kembali kotak area papan (tidak perlu centang auto-capture jika tema bidak tidak berubah).
- Overlay menggunakan Win32 `WDA_EXCLUDEFROMCAPTURE` (`0x00000011`), sehingga panah tetap terlihat jelas oleh Anda namun tidak tertangkap oleh `mss` (menghindari *feedback loop* deteksi bidak).
