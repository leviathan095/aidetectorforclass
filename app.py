import os
from typing import Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from utils.ai_analyzer import AIAnalyzerError, analyze_text_for_ai
from utils.citation_checker import parse_references_list, verify_citations
from utils.document_parser import count_words, parse_document

# Yerel geliştirme için .env dosyasını yükle
load_dotenv()

st.set_page_config(
    page_title="Akademik AI Detector, Atıf ve Kural Denetleyici",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_api_key(sidebar_input: str) -> Optional[str]:
    """
    API anahtarını öncelik sırasına göre okur:
    1. st.secrets (Streamlit Community Cloud)
    2. Ortam değişkenleri / .env (HuggingFace Spaces & Yerel)
    3. Sol menüdeki kullanıcı girişi
    """
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key and "BURAYA_KENDI" not in secret_key:
            return secret_key
    except Exception:
        pass

    env_key = os.getenv("GEMINI_API_KEY", "")
    if env_key:
        return env_key

    if sidebar_input and sidebar_input.strip():
        return sidebar_input.strip()

    return None


def main() -> None:
    st.title("🎓 Akademik AI Detector, Atıf ve Kural Denetleyici")
    st.markdown(
        "Akademik makale ve tezlerinizi **kurum yazım kuralları**, **gerçek atıf doğrulaması (Crossref API)** "
        "ve **yapay zeka kullanım izleri** açısından tek tıkla denetleyin."
    )

    # ---------------------------------------------------------
    # SIDEBAR: Kurum Kuralları ve API Ayarları
    # ---------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Denetim Ayarları")

        st.subheader("1. Kurum / Üniversite Kuralları")
        institution_choice = st.selectbox(
            "Kurum Şablonu Seçin",
            options=[
                "A Üniversitesi (Özet: maks. 350 kelime)",
                "B Üniversitesi (Özet: maks. 600 kelime)",
                "Özel Kural",
            ],
            index=0,
        )

        if institution_choice.startswith("A Üniversitesi"):
            institution_name = "A Üniversitesi"
            max_abstract_words = 350
        elif institution_choice.startswith("B Üniversitesi"):
            institution_name = "B Üniversitesi"
            max_abstract_words = 600
        else:
            institution_name = "Özel Kural"
            max_abstract_words = st.number_input(
                "Maksimum Özet Kelime Sınırı",
                min_value=50,
                max_value=2000,
                value=400,
                step=10,
            )

        check_keywords_rule = st.checkbox("Anahtar Kelime Sınırını Denetle", value=True)
        max_keywords = st.number_input(
            "Maksimum Anahtar Kelime Sayısı",
            min_value=1,
            max_value=15,
            value=5,
            step=1,
            disabled=not check_keywords_rule,
        )

        st.divider()
        st.subheader("2. Atıf Doğrulama Ayarları")
        max_citations_to_check = st.slider(
            "Crossref ile Taranacak Maks. Kaynak",
            min_value=3,
            max_value=30,
            value=10,
            help="Kaynakça çok uzunsa API bekleme süresini kısa tutmak için sınır belirleyebilirsiniz.",
        )

        st.divider()
        st.subheader("3. Yapay Zeka (Gemini) Ayarları")

        # Sistemde kayıtlı anahtar var mı kontrol et
        preconfigured_key = get_api_key("")
        if preconfigured_key:
            st.success("✅ API anahtarı sistem ayarlarından yüklendi.")
            sidebar_api_key = ""
        else:
            sidebar_api_key = st.text_input(
                "Google Gemini API Anahtarı",
                type="password",
                placeholder="AIzaSy...",
                help="Ücretsiz anahtar almak için: aistudio.google.com",
            )

        selected_model = st.selectbox(
            "Gemini Modeli",
            options=["gemini-2.5-flash", "gemini-2.5-pro"],
            index=0,
            help="Hızlı ve ekonomik analiz için gemini-2.5-flash önerilir.",
        )

    # ---------------------------------------------------------
    # 1. DOSYA YÜKLEME VE ÖN İŞLEME
    # ---------------------------------------------------------
    st.subheader("📄 1. Belge Yükleme")
    uploaded_file = st.file_uploader(
        "Denetlemek istediğiniz akademik makale veya tezi yükleyin (.pdf veya .docx)",
        type=["pdf", "docx"],
    )

    if uploaded_file is None:
        st.info("Başlamak için yukarıdaki alandan bir PDF veya Word (.docx) belgesi yükleyin.")
        return

    # Dosyayı oku ve ayrıştır
    try:
        file_bytes = uploaded_file.getvalue()
        parsed_doc = parse_document(file_bytes, uploaded_file.name)
    except Exception as e:
        st.error(f"Dosya okunurken bir hata oluştu: {e}")
        return

    if parsed_doc.is_empty_or_scanned:
        st.error(
            "⚠️ Yüklenen belgeden metin çıkarılamadı. Belge boş olabilir veya taranmış (görsel tabanlı) "
            "bir PDF olabilir. Lütfen metin katmanı içeren (seçilebilir metinli) bir PDF veya DOCX yükleyin."
        )
        return

    # Belge Özeti Metrikleri
    col1, col2, col3 = st.columns(3)
    col1.metric("Toplam Kelime Sayısı", f"{parsed_doc.total_words:,}".replace(",", "."))
    col2.metric(f"Tahmini {parsed_doc.unit_label} Sayısı", parsed_doc.unit_count)
    col3.metric(
        "Tespit Edilen Anahtar Kelime",
        len(parsed_doc.keywords) if parsed_doc.keywords else "Bulunamadı",
    )

    # Özet / Abstract Önizleme veya Manuel Giriş
    st.subheader("📝 Tespit Edilen Özet / Abstract")
    if parsed_doc.abstract_text:
        st.caption(
            f"Özet bölümü otomatik olarak yakalandı ({parsed_doc.abstract_word_count} kelime). "
            "Gerekirse aşağıdan düzenleyebilirsiniz:"
        )
        abstract_input = st.text_area(
            "Özet Metni",
            value=parsed_doc.abstract_text,
            height=180,
            label_visibility="collapsed",
        )
    else:
        st.warning(
            "Belge içinde standart bir 'Özet' veya 'Abstract' başlığı otomatik olarak tespit edilemedi. "
            "Kural kontrolü için özet metnini aşağıya manuel olarak yapıştırabilirsiniz:"
        )
        abstract_input = st.text_area(
            "Özet metnini manuel yapıştır",
            value="",
            height=180,
            placeholder="Makalenizin özet (abstract) kısmını buraya yapıştırın...",
        )

    # ---------------------------------------------------------
    # ANALİZ BAŞLATMA BUTONU
    # ---------------------------------------------------------
    st.divider()
    start_analysis = st.button("🚀 Kapsamlı Denetimi Başlat", type="primary", use_container_width=True)

    if not start_analysis:
        return

    active_api_key = get_api_key(sidebar_api_key)

    # Aşamalı ilerleme göstergesi
    with st.status("Denetim süreci yürütülüyor...", expanded=True) as status_box:
        # ADIM 1: Dosya doğrulama
        st.write("1️⃣ Dosya metni ve yapısal bölümler hazırlanıyor...")
        final_abstract = abstract_input.strip()
        final_abstract_words = count_words(final_abstract)

        # ADIM 2: Kurallar kontrol ediliyor
        st.write("2️⃣ Kurum yazım kuralları Python ile kesin olarak denetleniyor...")
        abstract_exceeded = final_abstract_words > max_abstract_words
        abstract_diff = final_abstract_words - max_abstract_words

        # ADIM 3: Atıflar taranıyor
        st.write("3️⃣ Kaynakça taranıyor ve Crossref API üzerinden doğrulanıyor...")
        citations_list = (
            parse_references_list(parsed_doc.references_section, max_items=max_citations_to_check)
            if parsed_doc.references_section
            else []
        )
        citation_results = []
        if citations_list:
            citation_progress = st.progress(0, text="Crossref API sorgulanıyor...")

            def _update_citation_bar(done: int, total: int) -> None:
                citation_progress.progress(
                    done / total,
                    text=f"Crossref API sorgulanıyor: {done}/{total} kaynak kontrol edildi",
                )

            citation_results = verify_citations(citations_list, progress_callback=_update_citation_bar)
            citation_progress.empty()

        # ADIM 4: Yapay zeka analizi yapılıyor
        st.write("4️⃣ Yapay zeka (AI) kullanım izleri Gemini API ile analiz ediliyor...")
        ai_result = None
        ai_error_message = None

        if not active_api_key:
            ai_error_message = (
                "Gemini API anahtarı girilmediği için Yapay Zeka analizi atlandı. "
                "Sol menüden API anahtarınızı girerek bu adımı etkinleştirebilirsiniz."
            )
        else:
            try:
                ai_result = analyze_text_for_ai(
                    text=parsed_doc.full_text,
                    api_key=active_api_key,
                    model_name=selected_model,
                )
            except AIAnalyzerError as err:
                ai_error_message = str(err)

        status_box.update(label="✅ Denetim tamamlandı!", state="complete", expanded=False)

    # =========================================================
    # SONUÇLAR BÖLÜMÜ
    # =========================================================
    st.header("📊 Denetim Raporu")

    # ---------------------------------------------------------
    # BÖLÜM A: KESİN KURAL KONTROLÜ
    # ---------------------------------------------------------
    st.subheader("📏 1. Kurum Kuralı Kontrolü")

    if not final_abstract:
        st.warning(
            "Özet metni boş olduğu için kelime sınırı kontrolü yapılamadı. "
            "Lütfen yukarıdaki alana özet metnini girip tekrar deneyin."
        )
    elif abstract_exceeded:
        st.error(
            f"Uyarı: Özet kısmı **{final_abstract_words} kelime**. Seçilen kurum (**{institution_name}**) "
            f"sınırı **{max_abstract_words} kelimedir**. Lütfen özeti **{abstract_diff} kelime** kısaltın."
        )
    else:
        st.success(
            f"Uygun: Özet kısmı **{final_abstract_words} kelime**. Seçilen kurum (**{institution_name}**) "
            f"sınırı olan **{max_abstract_words} kelime** limitine tam olarak uyuyor."
        )

    if check_keywords_rule:
        if parsed_doc.keywords:
            kw_count = len(parsed_doc.keywords)
            kw_display = ", ".join(parsed_doc.keywords)
            if kw_count > max_keywords:
                st.warning(
                    f"Anahtar Kelime Uyarısı: Belgede **{kw_count} adet** anahtar kelime tespit edildi "
                    f"(Sınır: **{max_keywords}**). Lütfen {kw_count - max_keywords} adet eksiltin. "
                    f"\n\n*Tespit edilenler:* {kw_display}"
                )
            else:
                st.success(
                    f"Anahtar Kelime Uygun: **{kw_count} adet** anahtar kelime tespit edildi "
                    f"(Sınır: **{max_keywords}**). \n\n*Tespit edilenler:* {kw_display}"
                )
        else:
            st.info(
                "Belgede standart 'Anahtar Kelimeler / Keywords' satırı otomatik tespit edilemedi."
            )

    # ---------------------------------------------------------
    # BÖLÜM B: ATIF DOĞRULAMA (CROSSREF API)
    # ---------------------------------------------------------
    st.divider()
    st.subheader("📚 2. Atıf Doğrulama Sonuçları (Crossref API)")

    if not parsed_doc.references_section:
        st.warning(
            "Belgede 'Kaynakça' veya 'References' başlığı tespit edilemediği için atıf doğrulaması yapılamadı."
        )
    elif not citation_results:
        st.warning(
            "Kaynakça bölümü bulundu ancak ayrıştırılabilir standart atıf kaydı çıkarılamadı."
        )
    else:
        verified_cnt = sum(1 for r in citation_results if r.status == "Doğrulandı")
        suspicious_cnt = sum(1 for r in citation_results if "Şüpheli" in r.status)
        not_found_cnt = sum(1 for r in citation_results if r.status == "Bulunamadı")
        api_err_cnt = sum(1 for r in citation_results if "API Hatası" in r.status)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Taranan Kaynak", len(citation_results))
        c2.metric("✅ Doğrulandı", verified_cnt)
        c3.metric("⚠️ Şüpheli", suspicious_cnt)
        c4.metric("❌ Bulunamadı", not_found_cnt)

        if api_err_cnt > 0:
            st.warning(
                f"{api_err_cnt} kaynak için Crossref API bağlantı/zaman aşımı hatası oluştu. "
                "Diğer kaynakların doğrulaması başarıyla tamamlandı."
            )

        df_citations = pd.DataFrame(
            [
                {
                    "Kaynak": r.raw_citation,
                    "API'de Bulunan Başlık": r.found_title,
                    "Benzerlik %": f"%{r.similarity_percent:.1f}",
                    "Durum": r.status,
                }
                for r in citation_results
            ]
        )

        st.dataframe(
            df_citations,
            use_container_width=True,
            hide_index=True,
        )

    # ---------------------------------------------------------
    # BÖLÜM C: YAPAY ZEKA (AI) KULLANIM ANALİZİ
    # ---------------------------------------------------------
    st.divider()
    st.subheader("🤖 3. Yapay Zeka (AI) Kullanım Analizi")

    if ai_error_message:
        st.error(f"AI Analizi Yapılamadı: {ai_error_message}")
    elif ai_result:
        prob = ai_result.ai_probability_percent

        ai_col1, ai_col2 = st.columns([1, 2])
        with ai_col1:
            st.metric("Tahmini AI Üretim Olasılığı", f"%{prob}")
            st.progress(prob / 100.0)
            if prob >= 70:
                st.error("Yüksek düzeyde yapay zeka üretim izi tespit edildi.")
            elif prob >= 40:
                st.warning("Orta düzeyde / karma (insan + AI düzenlemesi) izler mevcut.")
            else:
                st.success("Düşük yapay zeka olasılığı; metin ağırlıklı olarak özgün görünüyor.")

        with ai_col2:
            st.markdown("**Genel Dilsel Değerlendirme:**")
            st.info(ai_result.summary_assessment)
            st.caption(
                "ℹ️ **Not:** Bu oran kesin bir intihal veya yapay zeka kanıtı değildir; "
                "dilbilimsel örüntülere dayanan **tahmini bir olasılık** göstergesidir."
            )

        st.markdown("#### 🔍 Şüpheli Görülen 5 Cümle")
        for idx, item in enumerate(ai_result.flagged_sentences, start=1):
            with st.expander(f"Şüpheli Cümle #{idx}", expanded=(idx == 1)):
                st.markdown(f"> *\"{item.sentence}\"*")
                st.markdown(f"**Gerekçe:** {item.reason}")


if __name__ == "__main__":
    main()
