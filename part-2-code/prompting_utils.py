import os
import re
from collections import defaultdict
_ws = re.compile(r"\s+")

_SQL_START_RE = re.compile(r"^\s*(select|insert|update|delete)\b", re.I)
_CODEBLOCK_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.S | re.I)

_tb_pat = re.compile(r"([A-Za-z_]\w*)\s*\((.*?)\)", re.S)  # 形如: Movies(id INT, title TEXT)
_col_split = re.compile(r"\s*,\s*")

def _norm_sql(s: str) -> str:
    s = (s or "").strip()
    s = s.rstrip(";")
    s = _ws.sub(" ", s)
    return s


def read_schema(schema_path):
    '''
    Read the .schema file
    '''
    if not os.path.exists(schema_path):
        return {}

    txt = open(schema_path, "r", encoding="utf-8").read()

    schema = defaultdict(list)

    for tb, cols_blob in _tb_pat.findall(txt):
        cols = []
        for c in _col_split.split(cols_blob.strip()):
            if not c: 
                continue
            p = c.strip()
            m = re.match(r"([A-Za-z_]\w*)\s+([A-Za-z_]\w*)", p)
            if m: cols.append((m.group(1), m.group(2).upper()))
            else: cols.append((p, None))
        schema[tb].extend(cols)

    for ln in txt.splitlines():
        s = ln.strip()
        m = re.match(r"table\s*:\s*([A-Za-z_]\w*)", s, re.I)
        if m:
            schema.setdefault(m.group(1), [])
            continue
        m = re.match(r"column\s*:\s*([A-Za-z_]\w*)\.([A-Za-z_]\w*)\s+([A-Za-z_]\w*)?", s, re.I)
        if m:
            tb, col, typ = m.group(1), m.group(2), (m.group(3) or "").upper()
            schema[tb].append((col, typ or None))

    return dict(schema)
def schema_to_prompt(schema: dict, max_tables=8, max_cols_per_table=6, max_chars=800):

    parts = []
    for t, cols in list(schema.items())[:max_tables]:
        names = [c for c,_ in cols][:max_cols_per_table]
        parts.append(f"{t}({', '.join(names)})")
    s = "; ".join(parts)
    if len(s) > max_chars:
        s = s[:max_chars]
    print(f"Schema used in prompt: {s}")
    return f"schema: {s}"
def extract_sql_query(response):
    '''
    Extract the SQL query from the model's response
    '''
    if not response:
        return ""
    m = _CODEBLOCK_RE.search(response)
    if m:
        return _norm_sql(m.group(1))

    lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
    buf = []
    hit = False
    for ln in lines:
        if _SQL_START_RE.match(ln):
            hit = True
        if hit:
            buf.append(ln)
            if ln.lower().startswith(("q:", "question:", "explanation:", "reasoning:")):
                break
    return _norm_sql(" ".join(buf)) if buf else ""

def save_logs(output_path, sql_em, record_em, record_f1, error_msgs):
    '''
    Save the logs of the experiment to files.
    You can change the format as needed.
    '''
    with open(output_path, "w") as f:
        f.write(f"SQL EM: {sql_em}\nRecord EM: {record_em}\nRecord F1: {record_f1}\nModel Error Messages: {error_msgs}\n")