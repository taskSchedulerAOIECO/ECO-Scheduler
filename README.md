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
Dataset mentah (KIT ForHLR II dan Alibaba cluster-trace-v2018) terlalu besar untuk GitHub.
Unduh dari: [tautan Google Drive]

## Cara menjalankan
1. Buka notebook di Google Colab.
2. Jalankan `Notebook/EDA_Dataset_Penjadwalan.ipynb` terlebih dahulu untuk mengunduh dan membersihkan data.
3. Jalankan notebook Progres sesuai urutan nomornya.

## Anggota
Alya Irgina Mas'udah (L0123018) · Muhamad Afrian Suwandi (L0123087) · Muhammad Firman Ghani (L0123095)