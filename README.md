# toy-inventory-agent

סוכן AI למנהל/ת מחסן צעצועים, שעונה על השאלה "מה צריך להזמין היום, ובאיזו כמות?". הסוכן מפעיל ארבעה כלים: מלאי, סטטיסטיקות ביקוש, מדיניות מלאי (SS, ROP ו-EOQ) וטיוטת הזמנה. את הנוסחאות מחשב הקוד ולא המודל, וטיוטת הזמנה נכתבת רק אחרי שהמשתמש לוחץ "אשר".

פרויקט מסכם בקורס Vibe Coding (פרויקט 6 בנספח א׳ של ההנחיות). המפרט המלא נמצא ב-[`docs/spec.md`](docs/spec.md).

> **סטטוס:** שלד ומפרט. הקוד ייכנס בשלבים, דרך Pull Requests.

## מבנה

```
docs/spec.md          המפרט: הכלים, הנוסחאות, הלולאה והממשק
data/generate.py      יוצר את הנתונים הסינתטיים (seed קבוע)
src/tools.py          ארבעת הכלים
src/agent.py          לולאת הסוכן
app.py                האפליקציה (Streamlit)
eval/                 סט הבדיקה, קוד ההערכה ותוצאות כל ריצה
notebooks/            מחברות Colab שמריצות את הקוד מול מודל אמיתי (המפתח נקרא מ-Secrets)
tests/                טסטים (pytest), בלי קריאות ל-API
CLAUDE.md             הנחיות לכלי ה-AI שעובדים על הקוד
```

## התקנה והרצה

```bash
pip install -r requirements.txt
cp .env.example .env        # ממלאים BASE_URL, MODEL, LLM_API_KEY
python data/generate.py     # יוצר את קבצי ה-CSV בתיקייה data/
pytest                      # טסטים, בלי API
python -m eval.model_check --models openai/gpt-oss-120b,qwen/qwen3.8-27b   # בדיקת tool calling ראשונה
python -m eval.evaluate check                                              # בדיקת קובץ השאלות מול הנתונים
python -m eval.evaluate run --models openai/gpt-oss-120b,qwen/qwen3.8-27b --tag full --limit-requests 90
python -m eval.evaluate summary --tag full                                 # k/n ווילסון, לכל מודל ולכל סוג
python -m eval.selection --from eval/results/summary_full.json             # טבלת הבחירה (סינון וציון משוקלל)
streamlit run app.py
```

## משתני סביבה

| משתנה | מה זה |
|---|---|
| `BASE_URL` | כתובת ה-API של הספק (תואם OpenAI) |
| `MODEL` | שם המודל אצל הספק |
| `LLM_API_KEY` | המפתח. נשמר ב-`.env` מקומית, וב-Secrets של הפלטפורמה בדמו. לא נכנס ל-git |

## עבודה בריפו

- לא עושים commit ישירות ל-`main`. כל שינוי נעשה בענף (למשל `feature/stock-tool`) ונכנס דרך Pull Request.
- חבר/ת קבוצה אחר/ת עושה review ומאשר/ת לפני מיזוג.
- הודעת commit אומרת מה השתנה ולמה. למשל: `Add get_stock tool: returns on-hand, on-order and holding cost per item`.
