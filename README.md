# Chest X-Ray Classification — COVID-19 / Normal / Pneumonia

<p align="center">
  <img src="https://img.shields.io/badge/TensorFlow-2.19.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Kaggle-GPU%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white"/>
  <img src="https://img.shields.io/badge/Best%20Accuracy-98.34%25-2ecc71?style=for-the-badge"/>
</p>

---

## Türkçe

### Proje Hakkında

Bu proje, göğüs röntgeni (X-Ray) görüntülerini kullanarak **COVID-19**, **Normal** ve **Pnömoni (Pneumonia)** olmak üzere üç sınıf arasında otomatik sınıflandırma yapmayı amaçlayan bir derin öğrenme çalışmasıdır. Kaggle üzerinde NVIDIA Tesla T4 GPU ile çalıştırılmıştır.

### Veri Seti

İki farklı Kaggle veri seti bir araya getirilmiştir:

| Veri Seti | Kaynak |
|---|---|
| COVID-19 Radiography Database | [tawsifurrahman](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) |
| Chest X-Ray Pneumonia | [paultimothymooney](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) |

Sınıf dengesizliğini gidermek için her sınıftan **3.616 görüntü** seçilerek toplamda **10.848 görüntülük** dengeli bir veri seti oluşturulmuştur.

```
Dağılım:
  Train : 8.676 görüntü  (her sınıftan 2.892)
  Val   : 1.086 görüntü  (her sınıftan   362)
  Test  : 1.086 görüntü  (her sınıftan   362)
```

### Modeller

Üç farklı model eğitilmiş ve karşılaştırılmıştır:

| Model | Strateji | Test Accuracy |
|---|---|---|
| **Custom CNN** | Sıfırdan eğitim | — |
| **VGG16** | Transfer Learning + Fine-Tuning | **%98.34** |
| **ResNet50** | Transfer Learning + Fine-Tuning | — |

> **En iyi model: VGG16** — Test Accuracy = **0.9834**

### Yöntemler

- **Veri Ön İşleme:** Görüntüler 224x224 piksele yeniden boyutlandırılmıştır.
- **Veri Artırma (Augmentation):** Yatay çevirme, dönme (+-15 derece), zoom, kaydırma ve parlaklık ayarı.
- **Callbacks:** `EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`
- **Transfer Learning:** ImageNet ağırlıkları dondurularak özellik çıkarımı yapılmış, ardından Fine-Tuning aşamasında üst katmanlar açılmıştır.
- **Değerlendirme:** Confusion Matrix, Classification Report, ROC Eğrisi (One-vs-Rest, AUC)

### Kurulum ve Çalıştırma

```bash
# Gereksinimleri yükleyin
pip install tensorflow scikit-learn opencv-python matplotlib seaborn pandas

# Notebook'u çalıştırın
jupyter notebook chest-medical-imaging.ipynb
```

> **Not:** Veri setleri Kaggle üzerinden otomatik olarak çekilmektedir. Yerel çalıştırma için `COVID_DIR` ve `PNEUM_DIR` yollarını kendi sisteminize göre güncelleyin.

### Çıktı Dosyaları

```
best_chest_xray.keras          → En iyi modelin kaydedilmiş ağırlıkları
CustomCNN_best.keras
VGG16_p2_best.keras
ResNet50_p2_best.keras
*_history.png                  → Eğitim geçmişi grafikleri
*_evaluation.png               → Confusion Matrix + ROC eğrileri
model_comparison.png           → Model karşılaştırma grafiği
```

---

## English

### About the Project

This project is a deep learning study aimed at automatically classifying chest X-ray images into three categories: **COVID-19**, **Normal**, and **Pneumonia**. The experiments were run on Kaggle with an NVIDIA Tesla T4 GPU using TensorFlow 2.19.

### Dataset

Two separate Kaggle datasets were combined:

| Dataset | Source |
|---|---|
| COVID-19 Radiography Database | [tawsifurrahman](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) |
| Chest X-Ray Pneumonia | [paultimothymooney](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) |

To address class imbalance, **3,616 images** were sampled from each class, creating a balanced dataset of **10,848 images** in total.

```
Split:
  Train : 8,676 images  (2,892 per class)
  Val   : 1,086 images  (  362 per class)
  Test  : 1,086 images  (  362 per class)
```

### Models

Three different models were trained and compared:

| Model | Strategy | Test Accuracy |
|---|---|---|
| **Custom CNN** | Trained from scratch | — |
| **VGG16** | Transfer Learning + Fine-Tuning | **98.34%** |
| **ResNet50** | Transfer Learning + Fine-Tuning | — |

> **Best model: VGG16** — Test Accuracy = **0.9834**

### Methods

- **Preprocessing:** Images resized to 224x224 pixels.
- **Data Augmentation:** Horizontal flip, rotation (+-15 degrees), zoom, width/height shift, and brightness adjustment.
- **Callbacks:** `EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`
- **Transfer Learning:** ImageNet weights frozen for feature extraction, followed by a Fine-Tuning phase where the top layers were unfrozen.
- **Evaluation:** Confusion Matrix, Classification Report, ROC Curves (One-vs-Rest, AUC)

### Setup & Usage

```bash
# Install requirements
pip install tensorflow scikit-learn opencv-python matplotlib seaborn pandas

# Run the notebook
jupyter notebook chest-medical-imaging.ipynb
```

> **Note:** Datasets are pulled automatically from Kaggle. For local execution, update `COVID_DIR` and `PNEUM_DIR` paths to match your local directory structure.

### Output Files

```
best_chest_xray.keras          → Best model saved weights
CustomCNN_best.keras
VGG16_p2_best.keras
ResNet50_p2_best.keras
*_history.png                  → Training history plots
*_evaluation.png               → Confusion Matrix + ROC curves
model_comparison.png           → Model comparison chart
```

### Results Summary

The VGG16 model with fine-tuning achieved the best performance, reaching **98.34% test accuracy**, outperforming both the custom CNN built from scratch and ResNet50 under the same experimental setup.

---

## License

This project is for educational and research purposes. Please refer to the original dataset licenses on Kaggle before any commercial use.
