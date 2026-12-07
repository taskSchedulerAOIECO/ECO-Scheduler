# AO-IECO: Penjadwalan Tugas Hemat Energi

Kode dan hasil eksperimen untuk artikel *Evaluasi Educational Competition Optimizer dengan
Opposition-Based Learning Adaptif untuk Penjadwalan Tugas Hemat Energi pada Beban Kerja Nyata*
(Projek Akhir Kecerdasan Komputasional 2026).

## Isi repositori
| Folder | Isi |
|---|---|
| `Notebook/` | EDA dataset, Progres1 (implementasi), Progres2 (tuning), Progres3 & 3b (eksperimen utama dan kontrol) |
| `progres1/sched_core.py` | Inti kode: model penjadwalan, fungsi fitness, dan algoritma |
| `progres1/hasil/` | Hasil eksperimen Progres1–3 |
| `notebookCoba(sensitivitasBobot)/` | Notebook analisis sensitivitas bobot |
| `notebookCoba/hasil/` | Hasil analisis sensitivitas (Spearman, porsi idle) yang dipakai di Bab III.H |
| `figure(hasil)/` | Gambar 1–7 pada artikel |

## Dataset
Dataset mentah tidak disimpan di repositori ini; notebook mengunduhnya otomatis dari sumber resmi:
- KIT ForHLR II (Parallel Workloads Archive): https://www.cs.huji.ac.il/labs/parallel/workload/l_kit_fh2/
- Alibaba cluster-trace-v2018 (`batch_task`): https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/batch_task.tar.gz

## Cara menjalankan
1. Salin isi repositori ke Google Drive pada folder `MyDrive/Kecerdasan Komputasional/`
   (notebook memakai path ini secara langsung).
2. Buka notebook di Google Colab dan izinkan akses Google Drive.
3. Jalankan `Notebook/EDA_Dataset_Penjadwalan.ipynb` terlebih dahulu: notebook ini mengunduh dataset
   dan menyimpan versi bersihnya di `dataset/processed/` (dibutuhkan notebook Sensitivitas).
4. Jalankan notebook Progres1 → Progres2 → Progres3 → Progres3b (revisi), lalu Sensitivitas Bobot (revisi).
   Hasil tersimpan di `progres1/hasil/` dan `notebookCoba/hasil/`.

## Anggota
Alya Irgina Mas'udah    (L0123018)
Muhamad Afrian Suwandi  (L0123087)
Muhammad Firman Ghani   (L0123095)