# Baca Rupiah

Baca Rupiah mendeteksi delapan pecahan uang kertas, dari Rp1.000 sampai
Rp100.000, termasuk Rp75.000. Aplikasi membandingkan YOLO26n COCO (M0) dan
model Rupiah (M2) pada input yang sama. Inferensi berjalan di browser.
Satu deteksi yang melewati ambang suara dapat dibacakan dalam bahasa Indonesia.

- [Buka aplikasi delapan kelas](https://baca-rupiah-uas-2026.vercel.app/)
- [Tonton video presentasi final](https://github.com/gedehadrian/baca-rupiah-uas-2026/releases/download/uas-2026/video-presentasi-baca-rupiah-8-kelas.mp4)
- [Unduh PDF laporan delapan kelas](https://github.com/gedehadrian/baca-rupiah-uas-2026/releases/download/uas-2026/laporan-uas-baca-rupiah-8-kelas.pdf)
- [Lihat semua berkas rilis](https://github.com/gedehadrian/baca-rupiah-uas-2026/releases/tag/uas-2026)

## Hasil versi delapan kelas

Model ini dilatih ulang pada 1.771 gambar, divalidasi pada 149 gambar, dan
dievaluasi pada 184 foto. mAP50 M2 **87,64%** dan mAP50–95 **74,90%**.
Evaluasi aturan suara menghasilkan 117 nominal benar, 10 keliru, dan 57
permintaan mengambil foto ulang. Data uji Rp75.000 terbatas pada empat foto.
Metrik per pecahan dan log pelatihan tersedia di direktori `hasil`.

Versi lima kelas terdahulu memakai 150 foto uji. Hasil mAP50–95 M2 pada
eksperimen tersebut adalah 66,24%. [Buka mode lima kelas](https://baca-rupiah-uas-2026.vercel.app/?model=uas).

## Jalankan web di laptop

Unduh [model delapan kelas](https://github.com/gedehadrian/baca-rupiah-uas-2026/releases/download/uas-2026/model-baca-rupiah-8-kelas.zip),
lalu salin isi folder `web_models` ke `web/public/models`.

```powershell
cd web
npm ci
npm run dev
```

Pemakaian kamera membutuhkan localhost atau HTTPS. Build statis tersedia
melalui `npm run build`. Aplikasi tidak mengunggah foto untuk inferensi.

## Alur pelatihan

`prepare_rupiah8.py` menyusun split delapan kelas dari dataset lima kelas,
arsip anotasi proyek, dan referensi sisi depan serta belakang Rp75.000.
Siapkan manifesto sumber proyek dan label sebelum menjalankan skrip persiapan.
`periksa_dataset.py` memeriksa pasangan gambar dan label. Pelatihan memakai
Ultralytics 8.4.225, PyTorch CUDA, 12 epoch, ukuran 640, batch 16, dan seed 42.
Bobot awal adalah M2 lima kelas yang tersedia di bundel model sebelumnya.

```powershell
python periksa_dataset.py artifacts/dataset_rupiah8
python train_rupiah8.py --initial path/to/M2_best.pt
python evaluate_rupiah8.py --export
```

Jalankan ekspor setelah menyalin model ONNX dan berkas konfigurasi dari
bundel model agar mode lima kelas tetap tersedia.
