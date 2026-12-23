"""
MNIST El Yazısı Rakam Tanıma - YSA Quiz
Çalıştırma: python main.py
İlk çalıştırmada MNIST veri seti internet üzerinden indirilir.
"""
import json
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

SEED = 42
EPOCHS = 5
BATCH_SIZE = 64
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def main():
    # AŞAMA 1: Veri setini yükle ve hazırla
    print("\n=== AŞAMA 1: VERİ SETİ ===")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    print("Eğitim görüntüleri:", x_train.shape)
    print("Eğitim etiketleri:", y_train.shape)
    print("Test görüntüleri:", x_test.shape)
    print("Test etiketleri:", y_test.shape)

    # Beş örnek görüntüyü etiketleriyle kaydet
    fig, axes = plt.subplots(1, 5, figsize=(10, 2.5))
    for i, ax in enumerate(axes):
        ax.imshow(x_train[i], cmap="gray")
        ax.set_title(f"Etiket: {y_train[i]}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "ornek_goruntuler.png"), dpi=150)
    plt.close(fig)

    # Piksel değerlerini 0-255 aralığından 0-1 aralığına dönüştür
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    print("Normalize edilmiş piksel aralığı:",
          float(x_train.min()), "-", float(x_train.max()))

    # AŞAMA 2: Yapay sinir ağı modelini oluştur
    print("\n=== AŞAMA 2: MODEL MİMARİSİ ===")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28), name="giris_katmani"),
        tf.keras.layers.Flatten(name="duzlestirme"),
        tf.keras.layers.Dense(128, activation="relu", name="gizli_katman_1"),
        tf.keras.layers.Dense(64, activation="relu", name="gizli_katman_2"),
        tf.keras.layers.Dense(10, activation="softmax", name="cikis_katmani"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # Model özetini dosyaya da yaz
    summary_lines = []
    model.summary(print_fn=lambda line: summary_lines.append(line))
    with open(os.path.join(OUTPUT_DIR, "model_ozeti.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))

    # AŞAMA 3: Modeli eğit
    print("\n=== AŞAMA 3: EĞİTİM ===")
    history = model.fit(
        x_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=1,
    )

    # Eğitim geçmişini JSON olarak kaydet
    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }
    with open(os.path.join(OUTPUT_DIR, "egitim_gecmisi.json"), "w", encoding="utf-8") as f:
        json.dump(history_data, f, ensure_ascii=False, indent=2)

    # AŞAMA 4: Test et ve görselleştir
    print("\n=== AŞAMA 4: TEST VE GÖRSELLEŞTİRME ===")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test kaybı (loss): {test_loss:.4f}")
    print(f"Test doğruluğu (accuracy): {test_accuracy:.4%}")

    # Doğruluk grafiği
    plt.figure(figsize=(7, 4))
    plt.plot(history.history["accuracy"], label="Eğitim doğruluğu")
    plt.plot(history.history["val_accuracy"], label="Doğrulama doğruluğu")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Eğitim ve Doğrulama Doğruluğu")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "dogruluk_grafigi.png"), dpi=150)
    plt.close()

    # Kayıp grafiği
    plt.figure(figsize=(7, 4))
    plt.plot(history.history["loss"], label="Eğitim kaybı")
    plt.plot(history.history["val_loss"], label="Doğrulama kaybı")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Eğitim ve Doğrulama Kaybı")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "kayip_grafigi.png"), dpi=150)
    plt.close()

    # Test verisinden beş örnek üzerinde tahmin
    probabilities = model.predict(x_test[:5], verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    fig, axes = plt.subplots(1, 5, figsize=(11, 3))
    prediction_rows = []
    for i, ax in enumerate(axes):
        actual = int(y_test[i])
        predicted = int(predictions[i])
        confidence = float(np.max(probabilities[i]))
        ax.imshow(x_test[i], cmap="gray")
        ax.set_title(f"Tahmin: {predicted}\nGerçek: {actual}")
        ax.axis("off")
        prediction_rows.append({
            "ornek": i + 1,
            "tahmin": predicted,
            "gercek_etiket": actual,
            "guven": round(confidence, 4),
        })
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "tahmin_ornekleri.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUTPUT_DIR, "tahmin_sonuclari.json"), "w", encoding="utf-8") as f:
        json.dump(prediction_rows, f, ensure_ascii=False, indent=2)

    # Modeli ve ölçüm sonuçlarını kaydet
    model.save(os.path.join(OUTPUT_DIR, "mnist_model.keras"))
    results = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "test_accuracy_percent": round(float(test_accuracy) * 100, 2),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "loss_function": "sparse_categorical_crossentropy",
        "train_shape": list(x_train.shape),
        "test_shape": list(x_test.shape),
        "iterations_per_epoch": int(np.ceil(len(x_train) / BATCH_SIZE)),
        "total_iterations": int(np.ceil(len(x_train) / BATCH_SIZE)) * EPOCHS,
    }
    with open(os.path.join(OUTPUT_DIR, "sonuclar.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n=== TAMAMLANDI ===")
    print("Dosyalar outputs/ klasörüne kaydedildi.")
    print("Epoch başına iterasyon:", results["iterations_per_epoch"])
    print("Toplam iterasyon:", results["total_iterations"])


if __name__ == "__main__":
    main()
