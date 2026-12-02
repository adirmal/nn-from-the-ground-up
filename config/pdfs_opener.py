import os, sys
import threading
import webbrowser

from pathlib import Path
from difflib import SequenceMatcher




'''=========================== pdf searching funcs ====================='''
#names of pdfs
names = ["GradTest.pdf", "LeastSquaresPart1.pdf", "StochasticOPT.pdf"] 

PDF_DIR = Path(__file__).parent.parent / "notes"

#closest match searcher
def closest_match(name, pdfs_list, threshold=0.6):
    best_score = 0.0
    best_match = None
    for file_name in pdfs_list:
        candidate = file_name.casefold().removesuffix(".pdf")
        curr_score = SequenceMatcher(None, candidate, name).ratio()
        if curr_score > best_score:
            best_score = curr_score
            best_match = file_name

    if best_score >= threshold:
        return best_match

    else:
        return None

#matches closest to user input
def pdfs_input_matcher():
    pdf = input("insert the pdf you want to read -> ")
    clean_pdf = " ".join(pdf.strip("'\"").casefold().split())
    clean_pdf = clean_pdf.removesuffix(".pdf").strip()
    return closest_match(clean_pdf, names)

#opens the pdf if there is a close match
def open_pdf(path=None, page=None):
    if path is None:
        path = pdfs_input_matcher()
        if path is None:
            print("The pdf you entered isn't valid or its not in the list, try again")
            return
    full_path = (PDF_DIR / path).resolve()
    if not full_path.exists():
        print(f"File not found: {full_path}")
        return
    uri = full_path.as_uri()
    if page:
        uri += f"#page={page}"
    webbrowser.open(uri)


'''========================= end of pdf searching funcs ===================='''


'''========================= input listener ================================'''

def _listen():
    for line in sys.stdin:  # reads whatever you type in the terminal
        if line.strip().casefold() == "search":
            open_pdf() # asks for the name, then opens it

def start_search_listener():
    threading.Thread(target=_listen, daemon=True).start()

'''========================= end of input listener ================================'''