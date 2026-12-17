import difflib
import re
from dataclasses import dataclass
from typing import Callable, List, Optional

import requests

CROSSREF_API_URL = "https://api.crossref.org/works"
REQUEST_HEADERS = {
    "User-Agent": "AkademikDenetleyiciMVP/1.0 (https://streamlit.io; mailto:academic-checker@example.com)"
}


@dataclass
class CitationCheckResult:
    """Tek bir kaynağın Crossref API doğrulama sonucunu tutar."""
    raw_citation: str
    found_title: str
    similarity_percent: float
    status: str  # "Doğrulandı", "Şüpheli / Başlık Eşleşmiyor", "Bulunamadı", "API Hatası"
    doi: Optional[str] = None


def _normalize_for_comparison(text: str) -> str:
    """Başlık karşılaştırması için metni küçük harfe çevirip noktalama işaretlerinden arındırır."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_doi(citation: str) -> Optional[str]:
    """Atıf metni içinde DOI varsa ayıklar."""
    doi_pattern = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")
    match = doi_pattern.search(citation)
    if match:
        return match.group(1).rstrip(".,;)")
    return None


def extract_candidate_title(citation: str) -> str:
    """
    APA, IEEE veya benzeri kaynakça satırından makale/kitap başlığını ayıklamaya çalışır.
    Tırnak içi veya yıl (2021). sonrasındaki cümleyi önceliklendirir.
    """
    # 1. Çift tırnak içindeki başlıklar (IEEE / Chicago)
    quoted = re.search(r'[“"]([^”"]{10,250})[”"]', citation)
    if quoted:
        return quoted.group(1).strip()

    # 2. Yıl bilgisinden sonraki ilk cümle (APA: Yazar (2020). Başlık. Dergi...)
    after_year = re.search(r"\(\s*(?:19|20)\d{2}[a-z]?\s*\)\.\s*([^.?!]{10,250})", citation)
    if after_year:
        return after_year.group(1).strip()

    # 3. Başlangıçtaki [1] veya 1. numaralandırmayı temizle
    cleaned = re.sub(r"^\s*(?:\[\d+\]|\d+\.)\s*", "", citation).strip()
    return cleaned[:250]


def parse_references_list(references_text: str, max_items: int = 15) -> List[str]:
    """
    Kaynakça metnini tekil referans kayıtlarına böler.
    """
    if not references_text or not references_text.strip():
        return []

    # Numaralı liste formatı ([1] ... veya 1. ...) kontrolü
    numbered_splits = re.split(r"(?m)(?=^\s*(?:\[\d+\]|\d+\.\s+[A-ZÇĞİÖŞÜ]))", references_text)
    if len(numbered_splits) >= 3:
        raw_items = [item.strip() for item in numbered_splits if len(item.strip()) > 25]
    else:
        # Paragraf / satır bazlı bölme
        lines = [line.strip() for line in references_text.split("\n") if line.strip()]
        raw_items = []
        buffer = ""
        for line in lines:
            # Yeni bir kaynak satırı gibi görünüyorsa (Yazar, X. veya [1] veya büyük harfle başlayıp önceki nokta ile bittiyse)
            starts_new = bool(
                re.match(r"^(?:\[\d+\]|\d+\.|[A-ZÇĞİÖŞÜ][a-zçğıöşü]+,\s*[A-ZÇĞİÖŞÜ])", line)
            )
            if buffer and starts_new and len(buffer) > 30:
                raw_items.append(buffer.strip())
                buffer = line
            else:
                buffer = f"{buffer} {line}".strip() if buffer else line
        if buffer and len(buffer) > 25:
            raw_items.append(buffer.strip())

    # Satır içi fazla boşlukları temizle ve benzersizleştir
    cleaned_items = []
    for item in raw_items:
        one_line = re.sub(r"\s+", " ", item).strip()
        if len(one_line) >= 25 and one_line not in cleaned_items:
            cleaned_items.append(one_line)

    return cleaned_items[:max_items]


def calculate_title_similarity(raw_citation: str, api_title: str) -> float:
    """
    difflib.SequenceMatcher kullanarak çıkarılan başlık ve tüm atıf metni ile
    Crossref'ten dönen başlık arasındaki en yüksek benzerlik oranını (0-100) hesaplar.
    """
    if not api_title:
        return 0.0

    norm_api = _normalize_for_comparison(api_title)
    if not norm_api:
        return 0.0

    # Yöntem 1: Ayıklanan aday başlık ile doğrudan karşılaştırma
    candidate_title = extract_candidate_title(raw_citation)
    norm_candidate = _normalize_for_comparison(candidate_title)
    direct_ratio = difflib.SequenceMatcher(None, norm_candidate, norm_api).ratio()

    # Yöntem 2: API başlığı ham atıfın içinde alt dize olarak geçiyor mu?
    norm_full = _normalize_for_comparison(raw_citation)
    if norm_api in norm_full:
        substring_ratio = 1.0
    else:
        # Kayan pencere ile en iyi eşleşen parçayı bul
        api_len = len(norm_api)
        best_window_ratio = 0.0
        if len(norm_full) >= api_len:
            step = max(1, api_len // 6)
            for i in range(0, len(norm_full) - api_len + 1, step):
                window = norm_full[i : i + api_len]
                r = difflib.SequenceMatcher(None, window, norm_api).ratio()
                if r > best_window_ratio:
                    best_window_ratio = r
        substring_ratio = best_window_ratio

    best_score = max(direct_ratio, substring_ratio)
    return round(best_score * 100, 1)


def verify_single_citation(citation: str, timeout: int = 8) -> CitationCheckResult:
    """
    Tek bir kaynağı Crossref REST API üzerinden doğrular.
    Bağlantı hatası veya zaman aşımında çökmeden hata durumunu döndürür.
    """
    short_citation = citation if len(citation) <= 180 else citation[:177] + "..."
    doi = extract_doi(citation)

    try:
        item = None

        # 1. Önce DOI varsa doğrudan DOI uç noktasından sorgula
        if doi:
            doi_resp = requests.get(
                f"{CROSSREF_API_URL}/{doi}",
                headers=REQUEST_HEADERS,
                timeout=timeout,
            )
            if doi_resp.status_code == 200:
                item = doi_resp.json().get("message")

        # 2. DOI yoksa veya DOI bulunamadıysa bibliographic arama yap
        if item is None:
            query_text = extract_candidate_title(citation)
            if len(query_text) < 15:
                query_text = citation[:250]

            params = {
                "query.bibliographic": query_text,
                "rows": 1,
            }
            response = requests.get(
                CROSSREF_API_URL,
                params=params,
                headers=REQUEST_HEADERS,
                timeout=timeout,
            )
            response.raise_for_status()
            items = response.json().get("message", {}).get("items", [])
            if items:
                item = items[0]

        if not item:
            return CitationCheckResult(
                raw_citation=short_citation,
                found_title="—",
                similarity_percent=0.0,
                status="Bulunamadı",
                doi=doi,
            )

        titles = item.get("title", [])
        api_title = titles[0].strip() if titles else ""
        found_doi = item.get("DOI", doi)

        if not api_title:
            return CitationCheckResult(
                raw_citation=short_citation,
                found_title="Başlık bilgisi yok",
                similarity_percent=0.0,
                status="Bulunamadı",
                doi=found_doi,
            )

        similarity = calculate_title_similarity(citation, api_title)

        if similarity >= 75.0:
            status = "Doğrulandı"
        elif similarity >= 45.0:
            status = "Şüpheli / Başlık Eşleşmiyor"
        else:
            status = "Bulunamadı"

        return CitationCheckResult(
            raw_citation=short_citation,
            found_title=api_title,
            similarity_percent=similarity,
            status=status,
            doi=found_doi,
        )

    except requests.exceptions.Timeout:
        return CitationCheckResult(
            raw_citation=short_citation,
            found_title="Bağlantı zaman aşımına uğradı",
            similarity_percent=0.0,
            status="API Hatası (Zaman Aşımı)",
            doi=doi,
        )
    except requests.exceptions.RequestException:
        return CitationCheckResult(
            raw_citation=short_citation,
            found_title="Crossref API bağlantı hatası",
            similarity_percent=0.0,
            status="API Hatası (Bağlantı)",
            doi=doi,
        )
    except Exception:
        return CitationCheckResult(
            raw_citation=short_citation,
            found_title="Beklenmeyen doğrulama hatası",
            similarity_percent=0.0,
            status="API Hatası",
            doi=doi,
        )


def verify_citations(
    citations: List[str],
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> List[CitationCheckResult]:
    """
    Verilen kaynak listesini sırayla Crossref API üzerinden doğrular.
    """
    results: List[CitationCheckResult] = []
    total = len(citations)

    for idx, citation in enumerate(citations, start=1):
        result = verify_single_citation(citation)
        results.append(result)
        if progress_callback:
            progress_callback(idx, total)

    return results
