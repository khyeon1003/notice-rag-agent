"""HTML 파서 모듈 - HTML 태그를 제거하고 평문으로 변환합니다.

참고: 실제 운영 환경에서는 scraper에서 이미 vw-con div만 추출된 HTML이 전달됩니다.
"""

import re

from bs4 import BeautifulSoup

BLOCK_TAGS = ["p", "h1", "h2", "h3", "h4", "h5", "h6"]  # 일단 div 제거


def _prepare_blocks(soup: BeautifulSoup):  ##위에 태그 출바꿈으로 문장&문단 구분
    # br → 줄바꿈 1개
    for br in soup.find_all("br"):
        br.replace_with("\n")

    for name in BLOCK_TAGS:
        for el in soup.find_all(name):
            el.append("\n")

    # li는 앞에 "\n- " 붙이고 끝에 "\n" 추가
    for li in soup.find_all("li"):
        li.insert_before("\n- ")
        li.append("\n")


def _normalize_text(text: str) -> str:  ## 해당 부분 문단이 깨지는 상황이 있어 문단 구분하는 방식으로 변경
    text = text.replace("\u00a0", " ")  # NBSP
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def extract_image_urls_from_html(html_content: str) -> list[str]:
    """
    HTML에서 이미지 URL을 추출합니다.
    vw-con div만 포함된 HTML 문자열을 받습니다 (scraper에서 이미 추출됨).

    Args:
        html_content: vw-con div만 포함된 HTML 문자열

    Returns:
        이미지 URL 리스트
    """
    ##html.parser-> lxml로 변경
    soup = BeautifulSoup(html_content, "lxml")

    image_urls = []

    # img 태그에서 src 속성 추출
    for img in soup.find_all("img"):
        src = img.get("src")
        if src:
            image_urls.append(src)

    return image_urls


def html_to_text(html_content: str) -> str:
    """
    HTML 문자열에서 태그를 제거하고 평문 텍스트로 변환합니다.
    vw-con div만 포함된 HTML 문자열을 받습니다 (scraper에서 이미 추출됨).

    Args:
        html_content: vw-con div만 포함된 HTML 문자열

    Returns:
        태그가 제거된 평문 텍스트
    """
    ##html.parser-> lxml로 변경
    soup = BeautifulSoup(html_content, "lxml")

    # 스크립트와 스타일 태그 제거
    for script in soup(["script", "style"]):
        script.decompose()

    _prepare_blocks(soup)
    # 텍스트 추출 및 공백 정리
    text = soup.get_text(separator="\n", strip=False)  # 태그 경계를 줄바꿈으로 치환

    text = _normalize_text(text)

    text = normalize_broken_lines(text)
    text = merge_broken_sentences(text)
    return text


def html_to_text_with_ocr_replacements(html_content: str, ocr_results: dict[str, str | None]) -> str:
    """
    HTML 문자열에서 태그를 제거하고 평문 텍스트로 변환합니다.
    이미지 태그는 해당 OCR 결과로 치환됩니다.
    vw-con div만 포함된 HTML 문자열을 받습니다 (scraper에서 이미 추출됨).

    Args:
        html_content: vw-con div만 포함된 HTML 문자열
        ocr_results: OCR 결과 딕셔너리 {url: ocr_text}

    Returns:
        태그가 제거되고 이미지가 OCR 텍스트로 치환된 평문 텍스트
    """
    ##html.parser-> lxml로 변경
    soup = BeautifulSoup(html_content, "lxml")

    # 스크립트와 스타일 태그 제거
    for script in soup(["script", "style", "noscript", "template"]):
        script.decompose()

    # 이미지 태그를 OCR 텍스트로 치환
    for img in soup.find_all("img"):
        src = img.get("src")
        if src and src in ocr_results:
            ocr_text = ocr_results[src]
            if ocr_text:
                ## [이미지 텍스트] 태그 제거
                img.replace_with(f"\n\n{ocr_text}\n\n")
            else:
                ##실패시 제거
                img.decompose()

    # 텍스트 추출 및 공백 정리
    text = soup.get_text(separator="\n", strip=False)
    text = _normalize_text(text)

    text = normalize_broken_lines(text)
    text = merge_broken_sentences(text)
    return text


## html 후처리#
def normalize_broken_lines(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n")]

    paragraphs = []
    buf = []

    for line in lines:
        if not line:
            if buf:
                paragraphs.append(" ".join(buf))
                buf = []
        else:
            buf.append(line)

    if buf:
        paragraphs.append(" ".join(buf))

    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in paragraphs]
    return "\n\n".join(paragraphs)


def merge_broken_sentences(text: str) -> str:
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    merged = []
    buf = ""

    def is_sentence_end(line: str) -> bool:
        return bool(re.search(r"[.!?…]$", line))

    def is_new_paragraph(line: str) -> bool:
        # "1.", "1)", "(1)", "가." 같은 새 항목 시작 감지
        return bool(re.match(r"^(\(?\d+[\).]?|[가-힣]\.)", line))

    for line in lines:
        if not buf:
            buf = line
            continue

        if (not is_sentence_end(buf)) and (not is_new_paragraph(line)):
            buf += " " + line
        else:
            merged.append(buf)
            buf = line

    if buf:
        merged.append(buf)

    merged = [re.sub(r"\s+", " ", m).strip() for m in merged]
    return "\n\n".join(merged)
