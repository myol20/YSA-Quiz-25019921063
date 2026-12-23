# Antigravity için kısa proje talimatı

Bu proje, MNIST YSA quiz ödevidir. Önce mevcut dosyaları oku; gereksiz dosya veya mimari ekleme.

## Çalışma kuralları
- Ana uygulama `main.py` dosyasıdır.
- İstenen sabitler: Adam, 5 epoch, batch size 64, ReLU gizli katmanlar, 10 çıkış nöronu ve Softmax.
- Veri seti `tf.keras.datasets.mnist` üzerinden alınmalıdır.
- Mevcut kodu çalıştır, hata varsa yalnızca gerekli düzeltmeyi yap.
- Kullanıcı istemeden yeni framework, arayüz, API, veritabanı veya gereksiz bağımlılık ekleme.
- Model doğruluğu gibi sonuçları çalıştırmadan uydurma. Gerçek değerleri `outputs/sonuclar.json` dosyasından al.
- README'deki öğrenci numarası ve ölçüm placeholder'larını kullanıcı bilgisi olmadan doldurma.
- Sonuç görsellerini ve JSON çıktılarını `outputs/` içinde tut.
- Kod açıklamalarını Türkçe ve kısa tut.
- Her aşama tamamlandığında kısa bir özet ver; tüm projeyi baştan yazma.

## İlk yapılacaklar
1. Python ortamını ve bağımlılıkları kontrol et.
2. `pip install -r requirements.txt` komutunu çalıştır.
3. `python main.py` komutuyla modeli eğit.
4. Oluşan `outputs/` dosyalarını ve README'yi kontrol et.
5. GitHub'a yükleme adımlarını kullanıcıya açıkla; kullanıcı onayı olmadan uzak depoya push yapma.
