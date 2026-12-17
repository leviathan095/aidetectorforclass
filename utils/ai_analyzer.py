import json
import re
from typing import List

from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field, ValidationError


class FlaggedSentence(BaseModel):
    sentence: str = Field(
        description="Metinden birebir alınmış, yapay zeka üretimi şüphesi taşıyan cümle."
    )
    reason: str = Field(
        description="Bu cümlenin neden yapay zeka tarafından yazılmış gibi göründüğünün kısa Türkçe gerekçesi."
    )


class AIAnalysisResult(BaseModel):
    ai_probability_percent: int = Field(
        ge=0,
        le=100,
        description="Metnin yapay zeka tarafından üretilmiş olma olasılığı (0-100 arası tam sayı).",
    )
    summary_assessment: str = Field(
        description="Metnin üslubu, dilsel çeşitliliği ve akışı hakkında 2-3 cümlelik genel Türkçe değerlendirme."
    )
    flagged_sentences: List[FlaggedSentence] = Field(
        min_length=5,
        max_length=5,
        description="Metinden birebir alıntılanmış tam olarak 5 adet şüpheli cümle ve gerekçesi.",
    )


class AIAnalyzerError(Exception):
    """AI analizi sırasında oluşan kullanıcı dostu hataları temsil eder."""


def _clean_json_text(raw_text: str) -> str:
    """Olası markdown kod bloğu işaretlerini (```json ... ```) temizler."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def analyze_text_for_ai(
    text: str,
    api_key: str,
    model_name: str = "gemini-2.5-flash",
) -> AIAnalysisResult:
    """
    Google Gemini API kullanarak metni yapay zeka kullanım izleri açısından analiz eder
    ve Pydantic ile doğrulanmış katı JSON (AIAnalysisResult) döndürür.
    """
    if not api_key or not api_key.strip():
        raise AIAnalyzerError(
            "Gemini API anahtarı bulunamadı. Lütfen sol menüden geçerli bir API anahtarı girin."
        )

    if not text or len(text.strip()) < 100:
        raise AIAnalyzerError(
            "Yapay zeka analizi için metin çok kısa (en az 100 karakter gereklidir)."
        )

    # Token limitlerini aşmamak ve hızlı yanıt almak için metni güvenli boyuta kırp
    sample_text = text[:18000]

    prompt = f"""
Sen akademik metin inceleme ve adli dilbilim (forensic linguistics) konusunda uzman bir denetçisin.
Aşağıdaki akademik metni incele ve metnin büyük dil modelleri (ChatGPT, Claude, Gemini vb.) tarafından
üretilmiş veya yoğun şekilde yeniden yazılmış olma olasılığını değerlendir.

Değerlendirme kriterlerin:
- Aşırı tekdüze cümle uzunlukları ve ritim (düşük burstiness)
- Öngörülebilir geçiş kalıpları ("Sonuç olarak", "Bu bağlamda", "Öte yandan", "Bununla birlikte" vb. aşırı tekrarı)
- Yüzeysel, aşırı genelleyici veya içi boş akademik ifadeler
- Doğal yazar sesinin ve özgün eleştirel derinliğin eksikliği

KESİN KURALLAR:
1. Tüm açıklamalar ve gerekçeler **Türkçe** olmalıdır.
2. `ai_probability_percent` alanı 0 ile 100 arasında bir tam sayı olmalıdır.
3. `summary_assessment` alanı tam olarak 2-3 cümleden oluşan nesnel bir değerlendirme olmalıdır.
4. `flagged_sentences` listesinde **TAM OLARAK 5 ADET** öğe bulunmalıdır.
5. Her öğedeki `sentence` alanı aşağıdaki metinden **birebir** kopyalanmış gerçek bir cümle olmalıdır (uydurma veya özetleme yapma).

ANALİZ EDİLECEK AKADEMİK METİN:
\"\"\"
{sample_text}
\"\"\"
"""

    try:
        client = genai.Client(api_key=api_key.strip())
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=AIAnalysisResult,
                temperature=0.2,
            ),
        )
    except APIError as e:
        error_msg = str(e).lower()
        if "api_key_invalid" in error_msg or "invalid api key" in error_msg or "401" in error_msg or "403" in error_msg:
            raise AIAnalyzerError(
                "Geçersiz Gemini API anahtarı. Lütfen API anahtarınızı kontrol edip tekrar deneyin."
            ) from e
        if "429" in error_msg or "quota" in error_msg or "resource_exhausted" in error_msg:
            raise AIAnalyzerError(
                "Gemini API kullanım kotası (rate limit) aşıldı. Lütfen bir süre bekleyip tekrar deneyin."
            ) from e
        raise AIAnalyzerError(f"Gemini API iletişim hatası: {e}") from e
    except Exception as e:
        raise AIAnalyzerError(f"Yapay zeka servisine bağlanırken beklenmeyen bir hata oluştu: {e}") from e

    if not response or not response.text:
        raise AIAnalyzerError("Yapay zeka modelinden boş yanıt döndü. Lütfen tekrar deneyin.")

    cleaned_json = _clean_json_text(response.text)

    try:
        return AIAnalysisResult.model_validate_json(cleaned_json)
    except ValidationError:
        # Nadir durumlarda model 5'ten fazla/az cümle dönerse güvenli kurtarma dene
        try:
            data = json.loads(cleaned_json)
            flagged = data.get("flagged_sentences", [])
            if isinstance(flagged, list) and len(flagged) > 5:
                data["flagged_sentences"] = flagged[:5]
                return AIAnalysisResult.model_validate(data)
            raise AIAnalyzerError(
                "Yapay zeka modeli beklenen JSON şemasına (tam 5 cümle) uymayan bir yanıt üretti. "
                "Lütfen analizi tekrar çalıştırın."
            )
        except Exception as parse_err:
            raise AIAnalyzerError(
                "Yapay zeka çıktısı geçerli JSON formatında ayrıştırılamadı. Lütfen tekrar deneyin."
            ) from parse_err
