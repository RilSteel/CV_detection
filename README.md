# Wadai Vision Lab | Studi kasus 20
Bagaimana YOLO pretrained memberi label pada wadai Banjar, dan apakah hasilnya berubah saat kue yang sama dipindah dari piring ke kemasan?

## Mulai di Windows PowerShell
Buka folder yang memuat audit.py. Jika menggabungkan dengan repo lama, tinjau README dan .gitignore sebelum menyalin. Gunakan Python 3.11 atau 3.12.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe audit.py
```
Tanpa foto, 0/36 dan 0/18 wajar. Buka outputs/audit.csv untuk melihat semua nama. File itu dibuat ulang saat audit. Simpan catatan pribadi terpisah.
Buka checklist.html di browser HP untuk sesi lapangan. Coba centang lalu refresh. Jika browser HP hanya menampilkan pratinjau, buka di laptop. Centang tidak terhubung ke audit. Jangan hapus foto asli.

## Sesudah pemotretan
- Salin foto utama sendiri ke data/main. Satu kue per foto. K01 bingka mini, K02 cincin, K03 amparan tatak, K04 dessert box, K05 Donat King, K06 donat warung.
- Contoh K01_P_90.jpg dan K01_K_90.jpg memakai bingka yang sama pada sudut 90 derajat. P untuk piring, K untuk kemasan. Sudut lain 45 dan 30. Simpan foto ekstra di folder terpisah. Jangan beri kode P pada kotak terbuka. Catat perubahan dari rencana awal sebelum inference.
- JPG/JPEG, PNG dan WebP didukung. Untuk HEIC simpan asli dan siapkan salinan format yang didukung, jangan hanya mengganti ekstensi. Sebaiknya pilih JPEG sejak awal untuk foto bukti.
- Jalankan audit lagi. Cek secara manual minimal 20 foto, sumber sendiri, 3 kertas NIM + nomor kasus + tanggal terbaca, serta duplikat visual. Audit mendeteksi salinan byte identik. Periksa pula folder negative, multiple, occlusion dan videos secara manual. Foto internet hanya di development.
- Untuk analisis penyajian, bandingkan pasangan dengan sampel dan sudut sama. Laporkan pasangan yang tidak lengkap. Tiga sudut satu kue adalah pengamatan berulang.

## Inference setelah data siap
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
.\.venv\Scripts\python.exe deteksi.py --nim 310124023851
.\.venv\Scripts\python.exe deteksi.py --nim 310124023851 --foto K01_P_90
```
Baris kedua untuk batch resmi, ketiga untuk demo terpisah. Pastikan NIM benar. Bobot YOLO11n perlu internet saat pertama kali diunduh. Default conf 0.25. Untuk pembanding tambahkan --model yolo11s.pt dengan threshold sama. Simpan screenshot seluruh jendela terminal dari satu batch lengkap. Jangan gabung dengan demo. Cek jam laptop dan semua nama file. Setiap run menghasilkan folder baru dalam outputs, dengan hasil anotasi, log, rekap per kelas, koordinat boxes dan sumber_foto.txt untuk salinan foto sendiri. Kode S mengikuti urutan run, gunakan kode batch resmi untuk jurnal.
Semua kelas dipertahankan. Mean confidence kosong saat jumlah nol. Periksa posisi box untuk membedakan label pada kue dari label pada wadah. Jumlah box otomatis tidak mengukur akurasi. Jangan buang kegagalan. Tidak ada hasil eksperimen dalam paket ini.

## Cara mempelajari kode
1. Baca PLAN, scan dan pairs pada audit.py. Prediksi hasil jika hanya K01_P_90 dan K02_K_90 yang ada, lalu cek test_pair.
2. Baca summary pada deteksi.py dan test_summary. Dua score cake 0.5 dan 1 memberi mean 0.75. Donut tanpa box tidak memiliki mean.
3. Ikuti run dari model ke result.boxes, anotasi, CSV dan log. Test tanpa deteksi memakai stub sementara. Tes ini tidak mengunduh bobot atau menilai model.
4. Setelah menjalankan sendiri, pilih 5–10 baris inti termasuk NIM dan waktu untuk jurnal. Catat error asli dan screenshot saat terjadi. Susun ZIP tugas terpisah sesuai panduan. Tinjau izin dan privasi sebelum publikasi GitHub.

Tahap ini mencakup audit, checklist, CLI dan pengujian dasar. GUI, API, Docker, webcam/video inference, ROI, alert, filter kelas dan benchmark belum diimplementasikan.
