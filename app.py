from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import sqlite3
import pandas as pd
import os

app = FastAPI()

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <h2>Welcome to 7-Eleven Forecast</h2>
    <p>Go to <a href='/predictions'>View Predictions</a></p>
    """

@app.get("/predictions", response_class=HTMLResponse)
def get_predictions(store_id: str = None, sku: str = None, start_date: str = None, end_date: str = None):
    db_path = os.path.join(os.getcwd(), "predictions.db")
    if not os.path.exists(db_path):
        return "<h3 style='color:red'>⚠️ predictions.db not found.<br>Please run forpred.py first to generate data.</h3>"

    conn = sqlite3.connect(db_path)

    # --- Build SQL query dynamically ---
    query = "SELECT * FROM predictions WHERE 1=1"
    params = []
    if store_id:
        query += " AND store_id LIKE ?"
        params.append(f"%{store_id}%")
    if sku:
        query += " AND sku LIKE ?"
        params.append(f"%{sku}%")
    if start_date and end_date:
        query += " AND date BETWEEN ? AND ?"
        params.extend([start_date, end_date])
    elif start_date:
        query += " AND date >= ?"
        params.append(start_date)
    elif end_date:
        query += " AND date <= ?"
        params.append(end_date)

    query += " ORDER BY date LIMIT 200"
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()

    if df.empty:
        return f"<h3 style='color:red'>⚠️ No results found for your search.</h3><a href='/predictions'>Go back</a>"

    # --- Convert to HTML table ---
    html_table = df.to_html(index=False, classes='table', border=1)

    # --- Build the final HTML page ---
    html = f"""
    <html>
    <head>
      <title>7-Eleven Predictions</title>
      <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ text-align: left; padding: 8px; border: 1px solid #ccc; }}
        tr:nth-child(even) {{ background-color: #f9f9f9; }}
        th {{ background-color: #0078D4; color: white; }}
        input[type=text] {{ padding: 6px; margin-right: 10px; }}
        button {{ padding: 6px 12px; background-color: #0078D4; color: white; border: none; cursor: pointer; }}
        button:hover {{ background-color: #005fa3; }}
        h2 {{ color: #0078D4; }}
      </style>
    </head>
    <body>
      <h2>📊 7-Eleven Forecast Predictions (Search Below)</h2>

      <form method="get" action="/predictions">
        <label>Store ID:</label>
        <input type="text" name="store_id" value="{store_id or ''}">
        <label>SKU:</label>
        <input type="text" name="sku" value="{sku or ''}">
        <label>Start Date:</label>
        <input type="text" name="start_date" placeholder="YYYY-MM-DD" value="{start_date or ''}">
        <label>End Date:</label>
        <input type="text" name="end_date" placeholder="YYYY-MM-DD" value="{end_date or ''}">
        <button type="submit">Search</button>
      </form>

      <br>
      {html_table}
      <br>
      <a href="/">← Back to Home</a>
    </body>
    </html>
    """
    return html
