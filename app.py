import json
import keras
import numpy as np
from PIL import Image
import streamlit as st

# Sayfa Ayarları
st.set_page_config(
    page_title="Akıllı Bitki Hastalığı Teşhis Sistemi | Mehmet Akıcı",
    page_icon="🌿",
    layout="wide",
)

# 38 Sınıfın Türkçe Karşılıkları Sözlüğü
TURKCE_ISIMLER = {
    "Apple___Apple_scab": "Elma — Karaleke Hastalığı",
    "Apple___Black_rot": "Elma — Siyah Çürüklük",
    "Apple___Cedar_apple_rust": "Elma — Sedir Elma Pası",
    "Apple___healthy": "Elma — Sağlıklı Yaprak",
    "Blueberry___healthy": "Yaban Mersini — Sağlıklı Yaprak",
    "Cherry_(including_sour)___Powdery_mildew": "Kiraz / Vişne — Külleme Hastalığı",
    "Cherry_(including_sour)___healthy": "Kiraz / Vişne — Sağlıklı Yaprak",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": (
        "Mısır — Gri Yaprak Lekesi"
    ),
    "Corn_(maize)___Common_rust_": "Mısır — Yaygın Pas Hastalığı",
    "Corn_(maize)___Northern_Leaf_Blight": "Mısır — Kuzey Yaprak Yanıklığı",
    "Corn_(maize)___healthy": "Mısır — Sağlıklı Yaprak",
    "Grape___Black_rot": "Üzüm — Siyah Çürüklük",
    "Grape___Esca_(Black_Measles)": "Üzüm — Esca (Kara Kızamık) Hastalığı",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Üzüm — Yaprak Yanıklığı",
    "Grape___healthy": "Üzüm — Sağlıklı Yaprak",
    "Orange___Haunglongbing_(Citrus_greening)": (
        "Portakal — Turunçgil Yeşillenme Hastalığı"
    ),
    "Peach___Bacterial_spot": "Şeftali — Bakteriyel Leke",
    "Peach___healthy": "Şeftali — Sağlıklı Yaprak",
    "Pepper,_bell___Bacterial_spot": "Dolmalık Biber — Bakteriyel Leke",
    "Pepper,_bell___healthy": "Dolmalık Biber — Sağlıklı Yaprak",
    "Potato___Early_blight": "Patates — Erken Yaprak Yanıklığı",
    "Potato___Late_blight": "Patates — Geç Yaprak Yanıklığı (Mildiyö)",
    "Potato___healthy": "Patates — Sağlıklı Yaprak",
    "Raspberry___healthy": "Ahududu — Sağlıklı Yaprak",
    "Soybean___healthy": "Soya Fasulyesi — Sağlıklı Yaprak",
    "Squash___Powdery_mildew": "Kabak — Külleme Hastalığı",
    "Strawberry___Leaf_scorch": "Çilek — Yaprak Yanıklığı",
    "Strawberry___healthy": "Çilek — Sağlıklı Yaprak",
    "Tomato___Bacterial_spot": "Domates — Bakteriyel Leke",
    "Tomato___Early_blight": "Domates — Erken Yaprak Yanıklığı",
    "Tomato___Late_blight": "Domates — Geç Yaprak Yanıklığı (Mildiyö)",
    "Tomato___Leaf_Mold": "Domates — Yaprak Küfü",
    "Tomato___Septoria_leaf_spot": "Domates — Septorya Yaprak Lekesi",
    "Tomato___Spider_mites Two-spotted_spider_mite": (
        "Domates — İki Noktalı Kırmızı Örümcek"
    ),
    "Tomato___Target_Spot": "Domates — Hedef Leke Hastalığı",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": (
        "Domates — Sarı Yaprak Kıvırcıklık Virüsü"
    ),
    "Tomato___Tomato_mosaic_virus": "Domates — Mozaik Virüsü",
    "Tomato___healthy": "Domates — Sağlıklı Yaprak",
}


# Modeli ve Sınıf Listesini Önbelleğe Alarak Yükle
@st.cache_resource
def model_yukle():
  model = keras.models.load_model("bitki_hastalik_v2.keras")
  with open("siniflar.json", "r", encoding="utf-8") as f:
    siniflar = json.load(f)
  return model, siniflar


# Üst Başlık
st.title("🌿 Yapay Zekâ Destekli Bitki Hastalığı Teşhis Sistemi")
st.markdown(
    "**Geliştirici:** Mehmet Akıcı | *Bilecik Şeyh Edebali Üniversitesi"
    " Bilgisayar Mühendisliği* • [Portfolyo](https://mehmetakici.com) • [Canlı"
    " IoT Tarla Sistemi](https://mehmetakici.site)"
)
st.divider()

# Yan Menü
with st.sidebar:
  st.header("⚙️ Sistem Mimarisi")
  st.info(
      "**Model:** MobileNetV2 (Transfer Learning)\n\n"
      "**Sınıf Sayısı:** 38 Bitki & Hastalık Sınıfı\n\n"
      "**Giriş Boyutu:** 224x224 RGB\n\n"
      "**Framework:** TensorFlow / Keras 3"
  )
  st.markdown("---")
  st.caption(
      "Bu sistem, ESP32 tabanlı akıllı tarla sensör ağıyla entegre çalışacak"
      " şekilde geliştirilmiştir."
  )

# Ana Ekran Düzeni
col1, col2 = st.columns([1, 1.2], gap="large")

with col1:
  st.subheader("1. Yaprak Görüntüsü Yükle")
  yuklenen_dosya = st.file_uploader(
      "Analiz edilecek bitki yaprağı fotoğrafını seçin (JPG, PNG)",
      type=["jpg", "jpeg", "png"],
  )

  if yuklenen_dosya is not None:
    goruntu = Image.open(yuklenen_dosya).convert("RGB")
    st.image(goruntu, caption="Yüklenen Yaprak Görüntüsü", use_container_width=True)

with col2:
  st.subheader("2. Yapay Zekâ Analiz Sonucu")

  if yuklenen_dosya is None:
    st.warning("👈 Analizi başlatmak için sol taraftan bir yaprak fotoğrafı yükleyin.")
  else:
    try:
      with st.spinner("Derin öğrenme modeli görüntüyü analiz ediyor..."):
        model, siniflar = model_yukle()

        # Görüntüyü modele uygun hale getir
        img_resized = goruntu.resize((224, 224))
        img_array = np.array(img_resized, dtype=np.float32)
        img_batch = np.expand_dims(img_array, axis=0)

        # Tahmin yap
        tahminler = model.predict(img_batch, verbose=0)[0]
        en_yuksek_indeks = int(np.argmax(tahminler))
        ham_sinif = siniflar[en_yuksek_indeks]
        guven_skoru = float(tahminler[en_yuksek_indeks]) * 100
        turkce_sonuc = TURKCE_ISIMLER.get(ham_sinif, ham_sinif)

      # Sonuç Kartı
      if "healthy" in ham_sinif.lower():
        st.success(f"✅ **Tespit:** {turkce_sonuc}")
        st.metric(label="Model Güven Skoru", value=f"%{guven_skoru:.2f}")
        st.write(
            "Bitki yaprağında herhangi bir patolojik leke veya hastalık"
            " belirtisi tespit edilmedi."
        )
      else:
        st.error(f"⚠️ **Tespit Edilen Durum:** {turkce_sonuc}")
        st.metric(label="Model Güven Skoru", value=f"%{guven_skoru:.2f}")
        st.write(
            "**Öneri:** Hastalıgın  yayılımını önlemek için"
            " izole edilmesi, nem/sulama dengesinin kontrol edilmesi ve ilgili"
            " etmene yönelik tarımsal müdahale uygulanması önerilir."
        )

      # En yüksek 3 olasılık tablosu
      st.markdown("#### En Olası 3 Sınıf Dağılımı")
      top3_indeksler = np.argsort(tahminler)[::-1][:3]
      for idx in top3_indeksler:
        s_adi = TURKCE_ISIMLER.get(siniflar[idx], siniflar[idx])
        oran = float(tahminler[idx])
        st.write(f"**{s_adi}** — %{oran*100:.2f}")
        st.progress(min(max(oran, 0.0), 1.0))

    except Exception as e:
      st.error(f"Model yüklenirken veya tahmin yapılırken bir hata oluştu: {e}")