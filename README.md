# MNIST El Yazısı Rakam Tanıma (YSA Quiz)

## Öğrenci Bilgileri
- Ad Soyad: **Mustafa Yol**
- Öğrenci Numarası: **25019921063**

## Projenin Amacı
MNIST veri setindeki el yazısı rakam görüntülerini kullanarak 0-9 arasındaki rakamları sınıflandıran bir yapay sinir ağı geliştirmek.

## Veri Seti
MNIST veri seti; 28x28 piksel boyutunda gri tonlamalı 60.000 eğitim ve 10.000 test görüntüsü içerir. `tf.keras.datasets.mnist.load_data()` ile yüklenir.

## Kullanılan Teknolojiler
- Python
- TensorFlow / Keras
- NumPy
- Matplotlib

## Model Mimarisi
1. Giriş: 28x28 piksel
2. Flatten: Görüntüyü tek boyutlu vektöre dönüştürür.
3. Gizli katman 1: 128 nöron, ReLU
4. Gizli katman 2: 64 nöron, ReLU
5. Çıkış: 10 nöron, Softmax

Model parametre sayısı ve katman özeti çalıştırma sırasında `outputs/model_ozeti.txt` dosyasına kaydedilir.

## Eğitim Parametreleri
- Optimizer: Adam
- Epoch: 5
- Batch size: 64
- Loss: sparse_categorical_crossentropy
- Metrik: accuracy
- Normalizasyon: piksel değerleri 255'e bölünerek 0-1 aralığına getirilir.

## Çalıştırma
Terminalde proje klasörüne girip:

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Paketleri yükle ve projeyi çalıştır:
```bash
pip install -r requirements.txt
python main.py
```

İlk çalıştırmada MNIST veri setinin indirilmesi için internet bağlantısı gerekir. Çalışma sonunda grafikler, tahminler, model ve ölçüm dosyaları `outputs/` klasörüne kaydedilir.

## Sonuçlar
Gerçek eğitim sonuçları `outputs/sonuclar.json` dosyasından alınmıştır:

- Test doğruluğu: **%97.07** (`0.9707`)
- Test kaybı: **0.0953** (`0.095278`)

## Aşama 5 - Soruların Cevapları

### 1. Görüntüleri neden normalize ettiniz?
Görüntü pikselleri başlangıçta 0-255 aralığındadır. Bu değerleri 255'e bölerek 0-1 aralığına indirdim. Böylece sayısal değerler küçülür ve modelin daha dengeli ve verimli öğrenmesine yardımcı olur.

### 2. Çıkış katmanında neden 10 nöron kullandınız?
MNIST veri setinde 0, 1, 2, 3, 4, 5, 6, 7, 8 ve 9 olmak üzere 10 sınıf vardır. Her nöron bir rakam sınıfını temsil ettiği için 10 nöron kullandım.

### 3. Softmax aktivasyon fonksiyonunun görevi nedir?
Softmax, çıkış değerlerini 0-1 arasında olasılıklara dönüştürür. Bu olasılıkların toplamı 1 olur. En yüksek olasılığa sahip nöron modelin tahmin ettiği rakamdır.

### 4. Epoch başına ve toplam iterasyon sayısı kaçtır?
Tüm eğitim seti (60.000 görüntü) üzerinden teorik batch sayısı: `ceil(60000 / 64) = 938` iterasyondur. Son batch eksik olsa da işlendiği için yukarı yuvarlanır.

Toplam teorik iterasyon: `938 x 5 = 4690` iterasyondur.

*(Not: `main.py` içinde `validation_split=0.1` kullanıldığından gerçek eğitim 54.000 görüntü ile yapılır; bu durumda Keras çıktısında epoch başına `ceil(54000 / 64) = 844`, toplamda `844 x 5 = 4220` adım görünür.)*

### 5. Modelinizin başarı oranı nedir? Performans nasıl artırılabilir?
Test veri seti (10.000 görüntü) üzerinde elde edilen gerçek başarı oranı **%97.07** (`accuracy: 0.9707`), test kaybı ise **0.0953** olarak ölçülmüştür (`outputs/sonuclar.json`).

Performansı artırmak için daha fazla epoch denenebilir, gizli katmanlardaki nöron sayısı değiştirilebilir, öğrenme oranı ayarlanabilir, Dropout gibi düzenlileştirme yöntemleri kullanılabilir veya CNN gibi görüntü verilerine daha uygun bir mimari denenebilir.

## GitHub'a Yükleme
GitHub'da repository adını `YSA-Quiz-OgrenciNo` biçiminde oluşturun. `OgrenciNo` yerine kendi öğrenci numaranızı yazın. Repository Public olmalıdır. Proje klasöründeki dosyaları repository'ye yükleyip repository bağlantısını Google Classroom'a teslim edin.

> Not: `outputs/` klasöründeki sonuç dosyaları program çalıştırılınca oluşur. Sınav tesliminden önce bu klasörü de GitHub'a ekleyin.
