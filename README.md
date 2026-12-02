# Baca Rupiah

Demo Cloud Computing UAS. Aplikasi menampilkan deteksi YOLO26n COCO (M0) dan model
nominal Rupiah (M2) pada foto atau cuplikan kamera yang sama. Browser membacakan
nominal ketika satu deteksi M2 melewati ambang audio.

[Buka demo Baca Rupiah](https://baca-rupiah-uas-2026.vercel.app/)

## Data dan hasil

Dataset proyek menyiapkan 1.293 foto train, 106 foto validasi, dan 150 foto
test yang cocok dengan unggahan tim. Salah satu varian M2 dilatih dengan 1.203
foto train. Set demo 30 foto berasal dari sesi publik terpisah. Dataset foto
dan manifest disimpan dalam bundel lokal. Lima kelasnya Rp1.000, Rp2.000,
Rp5.000, Rp10.000, dan Rp20.000. Rasio foto kandidat tim pada dataset proyek
adalah 293/1.549 (18,92%). Atribusi data publik ada di data card.

| Model | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| M0 | 0.00% | 0.00% | 0.00% | 0.00% |
| M1 | 39.54% | 59.63% | 65.35% | 62.86% |
| M2 | 67.09% | 68.82% | 74.93% | 66.24% |

M2 dipilih dari rata-rata dua seed pada validasi. Pilihan akhir memakai
varian **Tambahan publik awal** pada seed **42**.
Precision M0 pada kelas nominal diberi nol sebagai konvensi karena tidak
ada kelas target COCO. Bobot M0 tetap menggunakan label COCO aslinya.

## Demo lokal

Salin isi direktori `web_models` dari bundel Model Baca Rupiah ke
`web/public/models`. Jalankan:

```powershell
cd web
npm ci
npm run dev
```

Kamera membutuhkan localhost atau HTTPS. Hosting statis memakai keluaran
`npm run build`. Prediksi dilakukan di browser.

## Pelatihan dan evaluasi

Gunakan Python, PyTorch dengan CUDA, Ultralytics 8.4.225, Pillow dan ONNX.
Versi yang dipakai pada laptop adalah Python 3.14 dan PyTorch 2.11 CUDA 12.8.
Ekstrak Dataset YOLO Baca Rupiah pada direktori kerja. Simpan bobot
`M0_yolo26n.pt` dari bundel model sebagai `artifacts/weights/yolo26n.pt`.

```powershell
python periksa_dataset.py dataset_uas --demo demo_uas
python reproduce_uas.py --dataset dataset_uas --output artifacts/reproduksi_uas
python evaluasi_uas.py --data dataset_uas --demo demo_uas --runs artifacts/reproduksi_uas/runs --web-assets
```

Setiap percobaan berjalan dengan 6 epoch dan batch 8. Rincian konfigurasi,
hasil per epoch, evaluasi, dan galeri tersedia pada bukti lokal.
Sumber publik utama adalah [Uang rupiah versi 4](https://universe.roboflow.com/project-lca4e/uang-rupiah-oyrxk-qkrud/dataset/4), CC BY 4.0.
