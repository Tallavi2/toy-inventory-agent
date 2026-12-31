# toy-inventory-agent

סוכן AI למנהל/ת מחסן צעצועים, שעונה על השאלה "מה צריך להזמין היום, ובאיזו כמות?". הסוכן מפעיל ארבעה כלים: מלאי, סטטיסטיקות ביקוש, מדיניות מלאי (SS, ROP ו-EOQ) וטיוטת הזמנה. את הנוסחאות מחשב הקוד ולא המודל, וטיוטת הזמנה נכתבת רק אחרי שהמשתמש לוחץ "אשר".

פרויקט מסכם בקורס Vibe Coding (פרויקט 6 בנספח א׳ של ההנחיות). המפרט המלא נמצא ב-[`docs/spec.md`](docs/spec.md).

## קישורים

- **האפליקציה (דמו חי):** https://toy-inventory-agent.streamlit.app
  האפליקציה רצה בשכבה החינמית של Streamlit Community Cloud, ו"נרדמת" אחרי זמן בלי שימוש. הטעינה הראשונה יכולה לקחת עשרות שניות.
- **עמוד הנחיתה:** https://tallavi2.github.io/toy-inventory-agent/ (כולל סרטון ההדגמה)
- **הדוח (PDF):** [`docs/report.pdf`](docs/report.pdf)
- **המצגת (PDF):** [`docs/deck.pdf`](docs/deck.pdf)

## מה יש באפליקציה

- **שיחה עם הסוכן:** שאלות בעברית, 5 כפתורי שאלות לדוגמה, ומתחת לכל תשובה אזור נפתח שמראה איזה כלי הופעל, עם אילו ארגומנטים ומה הוא החזיר.
- **להזמנה היום:** טבלה של הפריטים להזמנה עם תיבת סימון וכמות שאפשר לשנות, גרף ביקוש לכל פריט, וגרף של המלאי מול נקודת ההזמנה. התצוגה הזאת עובדת בלי מודל.
- **בסרגל הצד:** בחירת מודל מתוך המודלים שהשווינו, בחירת רמת שירות (90%, 95% או 99%) ו"שיחה חדשה".
- **אישור לפני כתיבה:** טיוטת הזמנה נכתבת רק אחרי לחיצה על "אשר". האכיפה בקוד, לא בפרומפט.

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
| `MODELS` | (לא חובה) כמה מודלים מופרדים בפסיק, לבחירה בסרגל הצד. למשל `openai/gpt-oss-120b,qwen/qwen3.8-27b` |
| `LLM_API_KEY` | המפתח. נשמר ב-`.env` מקומית, וב-Secrets של הפלטפורמה בדמו. לא נכנס ל-git |

## הערכה

הקוד ב-`eval/evaluate.py`, השאלות ב-`eval/questions.json`, והתוצאות של כל ריצה ב-`eval/results/`. כל שאלה רצה בשיחה חדשה, עם כלל נכונות שנכתב מראש. לכל מודל מחושבים k/n ורווח וילסון 95%, בסך הכול ולכל סוג שאלה. את ההרצה מול מודל אמיתי עושים ב-Colab, ב-`notebooks/evaluation.ipynb`.

## חלוקת העבודה

| חברה | מה עשתה |
|---|---|
| טל (Tallavi2) | מחולל הנתונים, שלושת כלי הקריאה, לולאת הסוכן, האפליקציה והעיצוב שלה, קוד ההערכה וטבלת הבחירה, הפריסה ל-Streamlit Cloud, הדוח והמצגת, review ל-PRs של ניצן |
| ניצן (Nitzan228) | review ואישור של PRs #1–#9, #11 ו-#12 (כולל הבאג שנתפס ב-#2), כלי הטיוטות `draft_purchase_request` (#10), סט 33 שאלות ההערכה (#13), עמוד הנחיתה (#14), ניסיון prompt injection (#15), וההערות שהובילו ל-PR #11 |

## עבודה בריפו

- לא עושים commit ישירות ל-`main`. כל שינוי נעשה בענף (למשל `feature/stock-tool`) ונכנס דרך Pull Request.
- חבר/ת קבוצה אחר/ת עושה review ומאשר/ת לפני מיזוג.
- הודעת commit אומרת מה השתנה ולמה. למשל: `Add get_stock tool: returns on-hand, on-order and holding cost per item`.
