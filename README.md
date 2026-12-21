[# Review Paper & Repositori GitHub: IndoNLU — Analisis Sentimen Bahasa Indonesia (SmSA) dengan IndoBERT

- **Nama:** Evan Edrin  
- **NPM:** 1052600013  
- **Kelas:** 1PJJMMSI01  
- **Mata Kuliah:** Implementasi Artificial Intelligence (Pertemuan 11)  

---

## 1. Deskripsi Permasalahan
Perkembangan pesat media sosial, forum daring, dan platform ulasan di Indonesia menghasilkan volume data teks berbahasa Indonesia yang sangat besar setiap harinya. Di dunia bisnis maupun layanan publik (seperti perbankan digital dan *e-commerce*), membaca ribuan komentar pengguna secara manual untuk mengetahui apakah sentimen pelanggan bersifat **positif, netral, atau negatif** sangat tidak efisien.

Selain persoalan skala, pemrosesan teks bahasa Indonesia memiliki tantangan khusus: minimnya standar tolok ukur (*benchmark*) terbuka sebelumnya serta banyaknya variasi bahasa tidak baku, singkatan, dan kalimat informal di internet. Penelitian **IndoNLU** (Wilie dkk., 2020) hadir untuk menjawab masalah ini dengan menyediakan *benchmark* terstandarisasi berisi 12 tugas pemrosesan bahasa alami bahasa Indonesia—salah satunya **SmSA (*Document-level Sentiment Analysis*)**—beserta model pralatih **IndoBERT** dan repositori kode terbuka di GitHub.

---

## 2. Ringkasan Metode Machine Learning / Deep Learning
Pendekatan utama yang digunakan pada paper dan repositori acuan adalah **Deep Learning berbasis arsitektur Transformer** dengan strategi *Transfer Learning*, yaitu **IndoBERT** (`indobert-base-p1` dan varian `large`):
- **Pre-training (Pelatihan Awal):** IndoBERT dilatih terlebih dahulu menggunakan korpus besar berbahasa Indonesia bernama **Indo4B** (±4 miliar kata dari berita, media sosial, Wikipedia, dan situs web) memakai tugas *Masked Language Modeling (MLM)*. Hasilnya, model sudah memahami tata bahasa, konteks dua arah (*bidirectional*), dan ragam bahasa informal Indonesia.
- **Fine-tuning (Penyesuaian Tugas):** Bobot pralatih IndoBERT kemudian ditambahkan lapisan klasifikasi linear (*classification head*) di bagian atas dan dilatih ulang secara spesifik pada dataset sentimen **SmSA** (3 kelas: *positive, neutral, negative*).
- Sebagai pembanding (*baseline*), paper juga menguji model non-Transformer seperti **BiLSTM** dan **mBERT** (*Multilingual BERT*), di mana IndoBERT terbukti unggul konsisten karena kosakata dan korpusnya khusus bahasa Indonesia.

---

## 3. Alur Proses: Pra-pemrosesan → Pemodelan → Evaluasi

1. **Pra-pemrosesan Data (*Preprocessing* & Tokenisasi):**
   - Dataset **SmSA** terdiri dari ±12.760 komentar/ulasan berbahasa Indonesia yang sudah dibagi ke dalam `train_preprocess.tsv` (±11.000 data), `valid_preprocess.tsv` (±1.260 data), dan `test_preprocess.tsv` (±500 data).
   - Teks dibersihkan secara ringan lalu diubah menjadi urutan sub-kata (*subword tokens*) menggunakan **WordPiece Tokenizer** bawaan IndoBERT (`BertTokenizer`), ditambahkan token khusus `[CLS]` dan `[SEP]`, serta dilakukan *padding/truncation* sesuai panjang maksimum urutan.
2. **Pemodelan (*Modeling & Fine-Tuning*):**
   - Memuat model pralatih `indobenchmark/indobert-base-p1` menggunakan pustaka **Hugging Face `transformers`** dan **PyTorch** (seperti pada notebook `examples/finetune_smsa.ipynb`).
   - Melakukan *fine-tuning* selama beberapa *epoch* menggunakan optimizer **Adam** dengan *learning rate* kecil (sekitar `3e-6` sampai `2e-5`) dan fungsi kerugian **Cross-Entropy Loss** untuk klasifikasi 3 kelas.
3. **Evaluasi (*Evaluation*):**
   - Kinerja model diukur pada data validasi dan data uji menggunakan metrik **Accuracy**, **Precision**, **Recall**, dan **Macro-Averaged F1-Score** (metrik utama *benchmark* SmSA agar ketiga kelas dinilai adil meski distribusinya tidak seimbang).
   - Pada paper IndoNLU, `IndoBERT-base` mencapai Macro F1 sekitar **87,7%–90,6%** dan `IndoBERT-large` mencapai hingga **~92,7%** pada SmSA, jauh mengungguli BiLSTM maupun *Multilingual BERT*.

---

## 4. Kelebihan dan Keterbatasan

### Kelebihan
- **Pemahaman Konteks Bahasa Indonesia Sangat Kuat:** Karena dilatih pada korpus khusus Indonesia (Indo4B), IndoBERT jauh lebih peka terhadap konteks negasi, imbuhan, dan gaya bahasa sehari-hari dibanding model *bag-of-words* (TF-IDF) maupun BiLSTM dari nol.
- **Reproducible & Terbuka:** Repositori GitHub menyediakan struktur kode yang rapi, dataset *benchmark* siap pakai, serta notebook contoh (`examples/finetune_smsa.ipynb`) yang mudah diadaptasi untuk berbagai kasus klasifikasi teks.
- **Integrasi Mudah dengan Hugging Face:** Model pralatih tersedia langsung di Hugging Face Hub (`indobenchmark/indobert-base-p1`) sehingga tidak perlu melatih dari nol.

### Keterbatasan
- **Kebutuhan Komputasi Lebih Tinggi:** Berbeda dengan Logistic Regression atau BiLSTM ringan yang cukup berjalan di CPU, *fine-tuning* IndoBERT membutuhkan **GPU** (misalnya T4 di Google Colab) agar waktu pelatihan tidak terlalu lama.
- **Keterbatasan Panjang Teks:** Arsitektur BERT membatasi panjang masukan maksimal **512 token**, sehingga dokumen yang sangat panjang harus dipotong (*truncation*).
- **Ketergantungan Struktur Folder Lokal & Dependensi:** Notebook contoh mengimpor modul lokal (`utils.forward_fn`, `utils.metrics`, `utils.data_utils`) melalui jalur relatif `../` sehingga tidak bisa langsung dijalankan mandiri di Colab tanpa mengkloning seluruh repositori terlebih dahulu.

---

## 5. Insight yang Diperoleh
1. **Lanjutan Logis dari Pertemuan 9 & 10:** Di Pertemuan 9 (TF-IDF + Logistic Regression) dan Pertemuan 10 (BiLSTM dari nol), dataset kecil (36 ulasan) membuat model kesulitan menangkap kata baru (`<OOV>`) dan negasi kompleks. *Transfer learning* melalui **IndoBERT** memecahkan masalah tersebut karena model sudah membawa "pengetahuan bahasa Indonesia" sejak awal.
2. **Pemilihan Metrik yang Tepat:** Untuk klasifikasi sentimen multi-kelas (Positif, Netral, Negatif), **Macro F1-Score** jauh lebih informatif daripada sekadar akurasi agar kelas minoritas (biasanya kelas *Netral*) tidak terabaikan.
3. **Rencana Pengembangan Mini Project:** Pipeline `finetune_smsa.ipynb` ini sangat cocok dijadikan fondasi **Mini Project** saya di pertemuan berikutnya, yaitu membangun sistem analisis sentimen otomatis untuk **ulasan pengguna aplikasi layanan digital/perbankan berbahasa Indonesia** (misalnya keluhan nasabah di Play Store) untuk mendeteksi isu layanan secara cepat.

---

## 6. Uji Coba Notebook di Google Colab
- **Notebook Acuan yang Diuji:** [`examples/finetune_smsa.ipynb`](https://github.com/IndoNLP/indonlu/blob/master/examples/finetune_smsa.ipynb)
- **Tautan Buka Langsung di Colab:** [Open in Google Colab](https://colab.research.google.com/github/IndoNLP/indonlu/blob/master/examples/finetune_smsa.ipynb)
- **Langkah yang Dicoba:** Membuka notebook langsung dari GitHub ke Google Colab, menyimpan salinan (*Copy to Drive*), lalu menjalankan sel pertama (*Run all* / *Run anyway*).
- **Hasil & Pesan Error yang Ditemui:**  
  Saat sel pertama dijalankan (47 detik), eksekusi berhenti pada baris 16 (`from utils.forward_fn import forward_sequence_classification`) dengan pesan **`ModuleNotFoundError: No module named 'utils'`**.
- **Analisis Penyebab & Solusi:**  
  Error ini terjadi karena ketika notebook dibuka langsung dari GitHub di Google Colab, hanya file `.ipynb`-nya saja yang dimuat ke sesi Colab—sedangkan modul pendukung internal milik repositori (`utils/forward_fn.py`, `utils/metrics.py`, `utils/data_utils.py`) dan dataset berada di folder induk (`../`) pada repositori GitHub. Agar dapat berjalan penuh di Colab, langkah perbaikannya adalah menambahkan sel kloning repositori di bagian atas notebook:
  ```bash
  !git clone https://github.com/IndoNLP/indonlu.git
  %cd indonlu/examples
  ```

![Hasil Uji Coba Colab](screenshot_colab.png)

---

## 7. Sumber Referensi
1. **Paper Utama:** Bryan Wilie, Karissa Vincentio, Genta Indra Winata, Samuel Cahyawijaya, Xiaohong Li, Zhi Yuan Lim, Sidik Soleman, Rahmad Mahendra, Pascale Fung, Syafri Bahar, & Ayu Purwarianti. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding*. Proceedings of the 1st Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the 10th International Joint Conference on Natural Language Processing (AACL-IJCNLP 2020), hal. 843–857.
   - **Link Paper (arXiv):** https://arxiv.org/abs/2009.05387
   - **DOI:** https://doi.org/10.48550/arXiv.2009.05387
2. **Repositori GitHub Acuan:** IndoNLP — IndoNLU Benchmark & Starter Code  
   - **Link GitHub:** https://github.com/IndoNLP/indonlu
   - **Notebook Acuan:** https://github.com/IndoNLP/indonlu/blob/master/examples/finetune_smsa.ipynb
](https://github.com/EvanEdrin/review-m11-evanedrin/tree/main)
