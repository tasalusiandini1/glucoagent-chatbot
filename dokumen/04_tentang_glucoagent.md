# Tentang GlucoAgent dan Arti Hasil Skrining

GlucoAgent adalah sistem multi-agent yang memperkirakan risiko diabetes berdasarkan data kesehatan sederhana. Sistem ini dilatih menggunakan dataset Pima Indians Diabetes dari National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK), yang berisi data 768 perempuan berusia minimal 21 tahun. Model klasifikasi yang digunakan adalah Random Forest dengan akurasi sekitar 75 persen pada data uji.

## Data yang dibutuhkan untuk skrining

Data yang dibutuhkan adalah kadar glukosa darah (hasil tes 2 jam setelah minum larutan gula), usia, indeks massa tubuh atau berat dan tinggi badan, tekanan darah diastolik (angka bawah pada hasil tensi), dan jumlah kehamilan (isi 0 bila belum pernah hamil atau laki-laki). Data tambahan seperti riwayat diabetes dalam keluarga, kadar insulin, dan ketebalan lipatan kulit lengan bersifat opsional; jika tidak diisi, sistem memakai nilai tengah (median) dari data latih.

## Arti tingkat risiko

Risiko TINGGI berarti probabilitas dari model 70 persen atau lebih. Pada data uji coba, sekitar 94 persen pasien di kelompok ini memang menderita diabetes. Sistem menyarankan segera berkonsultasi ke dokter untuk pemeriksaan HbA1c dan gula darah puasa.

Risiko SEDANG berarti probabilitas 40 sampai 70 persen, atau probabilitas rendah tetapi terdapat 3 faktor risiko klinis atau lebih. Sistem menyarankan pemeriksaan ulang dalam 3 bulan dan perbaikan pola makan serta aktivitas fisik.

Risiko RENDAH berarti probabilitas di bawah 40 persen. Sistem menyarankan mempertahankan pola hidup sehat dan melakukan skrining rutin setiap tahun.

TINJAUAN berarti data tidak lengkap atau tidak wajar, sehingga tidak diproses oleh model dan perlu diperiksa ulang.

## Batasan GlucoAgent

Hasil GlucoAgent adalah skrining awal untuk tujuan edukasi, bukan diagnosis medis. Model dilatih dengan data perempuan keturunan Pima, sehingga hasil untuk kelompok lain, termasuk laki-laki, mungkin kurang akurat. Keputusan medis harus selalu berdasarkan pemeriksaan dan konsultasi dengan tenaga kesehatan.
