import os
from typing import List, Dict, Any
from PIL import Image
import pypdfium2 as pdfium

SEARCH_DIRS = ["data/en_data/pdfs", "data/ohrbench", "data"]
DOMAINS = ["academic", "administration", "finance", "law", "manual", "news", "textbook"]

def resolve_pdf_path(doc_id: str) -> str:
    """Resolve PDF file path by checking direct path, domain folders, and alternate dirs."""
    filename = os.path.basename(doc_id)
    
    for sdir in SEARCH_DIRS:
        candidates = [
            os.path.join(sdir, f"{doc_id}.pdf"),
            os.path.join(sdir, f"{filename}.pdf"),
        ]
        for d in DOMAINS:
            candidates.append(os.path.join(sdir, d, f"{filename}.pdf"))
            
        for cand in candidates:
            if os.path.exists(cand):
                return cand
                
    # Fallback recursive search in data/
    for root, _, files in os.walk("data"):
        if f"{filename}.pdf" in files:
            return os.path.join(root, f"{filename}.pdf")
            
    raise FileNotFoundError(f"PDF not found for doc_id: {doc_id}")


def render_document_pages(
    pdf_path: str,
    doc_id: str,
    output_dir: str = "data/pages",
    dpi: int = 200
) -> List[Dict[str, Any]]:
    """
    Render PDF pages to PNG on disk with fixed DPI.
    Caches pages: reuses existing PNGs if already rendered.
    
    Returns list of page info dicts: {page_idx, image_path, width, height, dpi}.
    """
    doc_pages_dir = os.path.join(output_dir, doc_id.replace("/", "_"))
    os.makedirs(doc_pages_dir, exist_ok=True)
    
    scale = dpi / 72.0  # PDF standard is 72 DPI
    doc = pdfium.PdfDocument(pdf_path)
    pages_meta = []
    
    for page_idx, page in enumerate(doc):
        img_path = os.path.join(doc_pages_dir, f"{page_idx}.png")
        
        if os.path.exists(img_path):
            with Image.open(img_path) as img:
                w, h = img.size
        else:
            img = page.render(scale=scale).to_pil()
            img.save(img_path, format="PNG")
            w, h = img.size
            
        pages_meta.append({
            "doc_id": doc_id,
            "page_idx": page_idx,
            "image_path": img_path,
            "width": w,
            "height": h,
            "dpi": dpi
        })
        
    return pages_meta
