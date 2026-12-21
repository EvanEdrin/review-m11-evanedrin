# Review Paper dan GitHub: Analisis Sentimen Teks Bahasa Indonesia dengan IndoBERT (IndoNLU)

**Nama:** Evan Edrin  
**NPM:** 1052600013  
**Mata kuliah:** Implementasi AI – Pertemuan 11

---

## 1. Permasalahan

Tingginya pertumbuhan pengguna media sosial, forum daring, dan aplikasi digital di Indonesia menghasilkan ribuan komentar serta ulasan pengguna setiap hari. Membaca seluruh ulasan tersebut secara manual untuk mengetahui apakah sentimen pelanggan bersifat positif, netral, atau negatif sangat memakan waktu dan tidak efisien. Selain itu, teks bahasa Indonesia di internet banyak mengandung bahasa tidak baku dan singkatan, sehingga diperlukan sistem otomatis berbasis AI beserta tolok ukur (*benchmark*) terbuka yang memang dirancang khusus untuk bahasa Indonesia.

**Jenis data:** teks

## 2. Referensi

| | |
|---|---|
| **Judul paper** | IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding |
| **Penulis & tahun** | Bryan Wilie, Karissa Vincentio, Genta Indra Winata, Samuel Cahyawijaya, dkk. (2020) |
| **Jurnal / konferensi** | Proceedings of AACL-IJCNLP 2020, hal. 843–857 |
| **DOI / link paper** | https://doi.org/10.48550/arXiv.2009.05387 (https://arxiv.org/abs/2009.05387) |
| **Repositori GitHub** | https://github.com/IndoNLP/indonlu |

## 3. Metode

Paper ini memakai **Deep Learning** berbasis arsitektur Transformer dengan pendekatan *Transfer Learning*, yaitu **IndoBERT** (`indobert-base-p1` dan `indobert-large`). IndoBERT dilatih terlebih dahulu pada korpus teks bahasa Indonesia berskala besar bernama **Indo4B** (±4 miliar kata dari berita, media sosial, Wikipedia, dan situs web) menggunakan *Masked Language Modeling*, lalu di-*fine-tune* pada tugas analisis sentimen (SmSA) dengan menambahkan lapisan klasifikasi 3 kelas (*positive, neutral, negative*). Metode ini dipilih karena mampu memahami konteks kalimat secara dua arah (*bidirectional*) dan peka terhadap gaya bahasa informal Indonesia, jauh mengungguli BiLSTM maupun *Multilingual BERT*.

## 4. Alur Proses

1. **Data:** dataset **SmSA (*Document-level Sentiment Analysis*)** berisi ±12.760 komentar dan ulasan berbahasa Indonesia dalam 3 kelas sentimen (*positive, neutral, negative*), terbagi menjadi ~11.000 data latih, ~1.260 data validasi, dan ~500 data uji.
2. **Pra-pemrosesan:** teks dibersihkan secara ringan lalu ditokenisasi menjadi sub-kata menggunakan *WordPiece Tokenizer* bawaan IndoBERT (`BertTokenizer`), ditambahkan token khusus `[CLS]` dan `[SEP]`, serta dilakukan *padding/truncation* sesuai panjang maksimum.
3. **Pemodelan:** memuat model pralatih `indobenchmark/indobert-base-p1` menggunakan PyTorch dan Hugging Face `transformers` (seperti pada `examples/finetune_smsa.ipynb`), lalu dilatih ulang (*fine-tuning*) memakai optimizer Adam (*learning rate* `3e-6` hingga `2e-5`) dan *Cross-Entropy Loss*.
4. **Evaluasi:** model diuji pada data validasi dan data uji terpisah menggunakan metrik utama **Macro-Averaged F1-Score** (bersama Accuracy, Precision, dan Recall). Varian `IndoBERT-base` mencapai Macro F1 sekitar **87,7%–90,6%**, sedangkan `IndoBERT-large` mencapai hingga **~92,7%**.

## 5. Kelebihan

- Pemahaman konteks bahasa Indonesia sangat kuat (peka terhadap negasi, imbuhan, dan bahasa informal) karena dilatih khusus pada korpus Indo4B.
- Dataset *benchmark*, kode pelatihan, dan notebook contoh (`examples/finetune_smsa.ipynb`) tersedia terbuka di GitHub serta terintegrasi langsung di Hugging Face Hub.
- Performa konsisten mengungguli metode klasik maupun model multibahasa (mBERT) pada tugas analisis sentimen bahasa Indonesia.

## 6. Keterbatasan

- Proses *fine-tuning* membutuhkan komputasi GPU (tidak secepat Logistic Regression atau BiLSTM ringan di CPU).
- Panjang teks masukan terbatas maksimal 512 token sehingga dokumen yang sangat panjang harus dipotong.
- Notebook contoh mengimpor modul lokal repositori (`utils/`) melalui jalur relatif `../`, sehingga tidak bisa langsung berjalan mandiri di Colab tanpa mengkloning seluruh repositori terlebih dahulu.

## 7. Insight

Dibandingkan dengan praktikum Pertemuan 9 (TF-IDF + Logistic Regression) dan Pertemuan 10 (BiLSTM dari nol pada 36 ulasan), penggunaan *Transfer Learning* seperti IndoBERT jauh lebih efektif mengatasi masalah kata baru (`<OOV>`) dan konteks negasi karena model sudah dibekali pengetahuan bahasa Indonesia sejak awal. Untuk **mini project** mendatang, saya berencana mengadaptasi alur `finetune_smsa.ipynb` ini untuk menganalisis sentimen ulasan atau keluhan pengguna aplikasi layanan digital/perbankan berbahasa Indonesia, dengan tetap mengutamakan metrik **Macro F1-Score** agar kelas minoritas tidak terabaikan.

## 8. Uji Coba di Google Colab

**Notebook yang dicoba:** [`examples/finetune_smsa.ipynb`](https://github.com/IndoNLP/indonlu/blob/master/examples/finetune_smsa.ipynb) dari repositori `IndoNLP/indonlu` (dibuka di Google Colab melalui [tautan Colab ini](https://colab.research.google.com/github/IndoNLP/indonlu/blob/master/examples/finetune_smsa.ipynb)).

![Hasil Uji Coba Colab](screenshot_colab.png)

Catatan hasil uji coba (error yang ditemui):
> Saat notebook dibuka langsung dari GitHub di Google Colab, disalin ke Drive (*Copy to Drive*), lalu dijalankan (*Run all* / *Run anyway*), muncul `ModuleNotFoundError: No module named 'utils'` pada baris 16 (`from utils.forward_fn import forward_sequence_classification`) setelah 47 detik. Hal ini terjadi karena membuka file `.ipynb` langsung dari GitHub hanya memuat berkas notebook-nya tanpa menyertakan folder modul lokal `utils/` di repositori induk (`../`). Solusi yang perlu ditambahkan di sel paling atas Colab adalah mengkloning repositori terlebih dahulu dengan `!git clone https://github.com/IndoNLP/indonlu.git` lalu berpindah direktori ke `%cd indonlu/examples` sebelum menjalankan sel impor.

## 9. Sumber

1. Wilie, B., Vincentio, K., Winata, G. I., Cahyawijaya, S., Li, X., Lim, Z. Y., Soleman, S., Mahendra, R., Fung, P., Bahar, S., & Purwarianti, A. (2020). IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding. *Proceedings of AACL-IJCNLP 2020*, 843–857. https://doi.org/10.48550/arXiv.2009.05387
2. Repositori IndoNLU: https://github.com/IndoNLP/indonlu (Notebook SmSA: https://github.com/IndoNLP/indonlu/blob/master/examples/finetune_smsa.ipynb)
