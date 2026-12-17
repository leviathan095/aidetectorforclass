import io
import re
from dataclasses import dataclass
from typing import List, Optional

from docx import Document
from pypdf import PdfReader


@dataclass
class ParsedDocument:
    """Yüklenen belgeden çıkarılan yapılandırılmış verileri tutar."""
    full_text: str
    total_words: int
    unit_count: int          # PDF için sayfa sayısı, DOCX için paragraf sayısı
    unit_label: str          # "Sayfa" veya "Paragraf"
    abstract_text: Optional[str]
    abstract_word_count: int
    keywords: List[str]
    references_section: Optional[str]
    is_empty_or_scanned: bool


def count_words(text: str) -> int:
    """Türkçe karakterleri destekleyen kesin kelime sayımı yapar."""
    if not text or not text.strip():
        return 0
    tokens = re.findall(r"\b[\w]+(?:['’-][\w]+)*\b", text, flags=re.UNICODE)
    return len(tokens)


def _clean_text(text: str) -> str:
    """Satır sonu tirelemelerini ve fazla boşlukları temizler."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Satır sonundaki kelime bölme tirelerini birleştir
    text = re.sub(r"-\n(?=[a-zçğıöşü])", "", text)
    # Çoklu boşlukları tek boşluğa indir (satır sonlarını koruyarak)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_abstract(text: str) -> Optional[str]:
    """
    Metin içerisinden 'Özet' veya 'Abstract' bölümünü regex ile yakalar.
    Anahtar Kelimeler, Keywords veya Giriş başlıklarına kadar olan kısmı alır.
    """
    start_pattern = re.compile(
        r"(?im)^\s*(?:ÖZET|Özet|ABSTRACT|Abstract)\s*[:\-–—]?\s*$"
        r"|(?im)^\s*(?:ÖZET|Özet|ABSTRACT|Abstract)\s*[:\-–—]\s+"
    )
    end_pattern = re.compile(
        r"(?im)^\s*(?:"
        r"anahtar\s+(?:kelimeler|sözcükler)|"
        r"key\s*words?|"
        r"abstract|özet|"
        r"(?:1\.?\s*)?(?:giriş|introduction|amaç|background|genel\s+bilgiler)"
        r")\b"
    )

    match = start_pattern.search(text)
    if not match:
        return None

    after_heading = text[match.end():].strip()
    end_match = end_pattern.search(after_heading)

    if end_match:
        abstract_candidate = after_heading[:end_match.start()].strip()
    else:
        # Bitiş başlığı bulunamazsa ilk 3500 karakter veya ilk iki çift satır sonuna kadar al
        paragraphs = after_heading.split("\n\n")
        abstract_candidate = "\n\n".join(paragraphs[:2]).strip()[:3500]

    if count_words(abstract_candidate) < 10:
        return None

    return abstract_candidate


def extract_keywords(text: str) -> List[str]:
    """
    'Anahtar Kelimeler' veya 'Keywords' satırını bulur ve virgül/noktalı virgül ile ayırır.
    """
    pattern = re.compile(
        r"(?im)^\s*(?:anahtar\s+(?:kelimeler|sözcükler)|key\s*words?)\s*[:\-–—]\s*(.+?)(?:\n\s*\n|\n(?=[A-ZÇĞİÖŞÜ0-9]{1,3}\.?\s)|$)",
        flags=re.DOTALL,
    )
    match = pattern.search(text)
    if not match:
        return []

    raw_keywords = match.group(1).strip()
    # Tek satır sonlarını boşluğa çevir
    raw_keywords = re.sub(r"\s*\n\s*", " ", raw_keywords)
    # Sonundaki noktayı temizle
    raw_keywords = raw_keywords.rstrip(".")

    # Virgül, noktalı virgül veya orta nokta ile böl
    parts = re.split(r"[,;·•]", raw_keywords)
    keywords = [kw.strip() for kw in parts if kw.strip() and len(kw.strip()) <= 60]
    return keywords


def extract_references_section(text: str) -> Optional[str]:
    """
    Belgenin son kısımlarındaki 'Kaynakça / References' bölümünü yakalar.
    İçindekiler tablosuyla karışmaması için metindeki son eşleşmeyi tercih eder.
    """
    ref_heading_pattern = re.compile(
        r"(?im)^\s*(?:\d+\.?\s*)?(?:KAYNAKÇA|KAYNAKLAR|REFERANSLAR|REFERENCES|BIBLIOGRAPHY|WORKS\s+CITED)\s*$"
    )
    matches = list(ref_heading_pattern.finditer(text))
    if not matches:
        return None

    # Genellikle kaynakça belgenin sonlarına yakındır; son eşleşmeyi al
    last_match = matches[-1]
    ref_text = text[last_match.end():].strip()

    # Ekler (Appendix) gibi sonradan gelen bölümleri kes
    stop_pattern = re.compile(
        r"(?im)^\s*(?:EKLER|EK\s+\d+|APPENDIX|APPENDICES|ÖZGEÇMİŞ|CURRICULUM\s+VITAE)\b"
    )
    stop_match = stop_pattern.search(ref_text)
    if stop_match:
        ref_text = ref_text[:stop_match.start()].strip()

    return ref_text if len(ref_text) > 20 else None


def parse_document(file_bytes: bytes, filename: str) -> ParsedDocument:
    """
    PDF veya DOCX dosyasını okur ve tüm yapısal bilgileri döndürür.
    """
    lower_name = filename.lower()
    raw_text = ""
    unit_count = 0
    unit_label = "Sayfa"

    if lower_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        unit_count = len(reader.pages)
        unit_label = "Sayfa"
        pages_text = []
        for page in reader.pages:
            extracted = page.extract_text() or ""
            pages_text.append(extracted)
        raw_text = "\n\n".join(pages_text)

    elif lower_name.endswith(".docx"):
        doc = Document(io.BytesIO(file_bytes))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        unit_count = len(paragraphs)
        unit_label = "Paragraf"
        raw_text = "\n\n".join(paragraphs)

    else:
        raise ValueError("Desteklenmeyen dosya formatı. Lütfen .pdf veya .docx dosyası yükleyin.")

    cleaned_text = _clean_text(raw_text)
    total_words = count_words(cleaned_text)

    # Görsel tabanlı (taranmış) veya boş belge kontrolü
    is_empty_or_scanned = total_words < 20

    abstract_text = None if is_empty_or_scanned else extract_abstract(cleaned_text)
    abstract_word_count = count_words(abstract_text) if abstract_text else 0
    keywords = [] if is_empty_or_scanned else extract_keywords(cleaned_text)
    references_section = None if is_empty_or_scanned else extract_references_section(cleaned_text)

    return ParsedDocument(
        full_text=cleaned_text,
        total_words=total_words,
        unit_count=unit_count,
        unit_label=unit_label,
        abstract_text=abstract_text,
        abstract_word_count=abstract_word_count,
        keywords=keywords,
        references_section=references_section,
        is_empty_or_scanned=is_empty_or_scanned,
    )
