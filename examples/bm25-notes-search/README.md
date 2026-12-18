# BM25 Notes Search

An independent, local practice tool using three made-up notes. Not coursework or a screening submission.

## Run on Windows

Extract the ZIP, open a terminal in the extracted folder, and run:

    py search.py "Python CSV"
    py -m unittest -v

On macOS or Linux replace py with python3. No packages or internet connection are needed.

## Result kaise parhna hai

- **Index** batata hai ke query ke words kin notes mein hain.
- **Score** batata hai note kitna match karta hai. Har word ka score alag bhi dikhta hai.
- "Python CSV" par Note 1 upar aata hai, kyunki dono words match hote hain.
- "website" par sirf Note 2 aata hai. "weather" par koi match nahi aata.
- Notes ki list search.py mein edit kar sakte ho. Ye word-based search hai; ye meanings ya translations guess nahi karta.
