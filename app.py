from functools import wraps
import os
import re
import json
import urllib.error
import urllib.request
from datetime import datetime
import csv
import warnings
import numpy as np
import pandas as pd
pd.set_option("future.no_silent_downcasting", True)
import io
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from openpyxl.utils import get_column_letter
from werkzeug.utils import secure_filename


app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "college-dashboard-local")
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
app.config["MAX_UPLOAD_FILE_SIZE"] = app.config["MAX_CONTENT_LENGTH"]

ALLOWED = {"csv", "xlsx", "xls"}
DEMO_USER = os.environ.get("DASHBOARD_USER", "admin")
DEMO_PASSWORD = os.environ.get("DASHBOARD_PASSWORD", "admin123")
DRILLDOWN_ROW_LIMIT = 80
DRILLDOWN_COLUMN_LIMIT = 12
LOCAL_AI_MODEL = os.environ.get("LOCAL_AI_MODEL", "llama3.2")
LOCAL_AI_URL = os.environ.get("LOCAL_AI_URL", "http://127.0.0.1:11434/api/generate")

# Google Gemini (used for the voice assistant). Set GEMINI_API_KEY in the environment.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_URL = os.environ.get(
    "GEMINI_URL",
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
)

UPLOAD_MODULES = [
    {
        "kind": "marks",
        "label": "Student Marks File",
        "short": "Student Marks",
        "help": "Upload student marks, internal marks, or pending marks data.",
    },
    {
        "kind": "result",
        "label": "Result Status File",
        "short": "Result",
        "help": "Upload result status, publication status, or marks-ready data.",
    },
    {
        "kind": "admission",
        "label": "Admission Status File",
        "short": "Admission",
        "help": "Upload admission, application, verification, or enrollment status data.",
    },
    {
        "kind": "seat_matrix",
        "label": "Seat Matrix File",
        "short": "Seat Matrix",
        "help": "Upload programme-wise seat capacity data to merge with admission status.",
    },
    {
        "kind": "registration",
        "label": "Registration File",
        "short": "Registration",
        "help": "Upload registration number, enrollment, roll number, or registration status data.",
    },
    {
        "kind": "student_attendance",
        "label": "Student Attendance File",
        "short": "Student Attendance",
        "help": "Upload student attendance percentage, present/total, or attendance status data.",
    },
    {
        "kind": "employee_attendance",
        "label": "Employee Attendance File",
        "short": "Employee Attendance",
        "help": "Upload employee attendance percentage, present/total, or staff status data.",
    },
    {
        "kind": "practical",
        "label": "Practical Mark File",
        "short": "Practical Mark",
        "help": "Upload practical marks, lab marks, PRI, examiner, or duty status data.",
    },
]
UPLOAD_LABELS = {module["kind"]: module["label"] for module in UPLOAD_MODULES}
MODULE_SECTIONS = {
    "marks": "marks",
    "result": "results",
    "admission": "admission",
    "seat_matrix": "admission",
    "registration": "registration",
    "student_attendance": "students",
    "employee_attendance": "employees",
    "practical": "practical",
}


def allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED


def module_dir(kind):
    return os.path.join(app.config["UPLOAD_FOLDER"], kind)


def file_too_large(filepath):
    return os.path.getsize(filepath) > app.config["MAX_UPLOAD_FILE_SIZE"]


def looks_like_seat_matrix_filename(filename):
    key = filename.lower().replace(" ", "_")
    return "seat" in key and ("matrix" in key or "capacity" in key)


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("logged_in"):
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


def load_df(filepath):
    ext = filepath.rsplit(".", 1)[1].lower()
    if ext == "csv":
        file_size = os.path.getsize(filepath)
        if file_size > 50 * 1024 * 1024:  # >50 MB: read in chunks
            chunks = []
            try:
                for chunk in pd.read_csv(
                    filepath,
                    dtype=str,
                    low_memory=True,
                    chunksize=CHUNK_ROWS,
                    on_bad_lines="skip",
                    skipinitialspace=True,
                ):
                    chunk = chunk.replace(["NULL", "null", "None", ""], np.nan).infer_objects(copy=False)
                    chunk.columns = [str(c).strip() for c in chunk.columns]
                    chunks.append(chunk)
            except Exception:
                chunks = []
            if chunks:
                return pd.concat(chunks, ignore_index=True, sort=False)
        try:
            df = pd.read_csv(filepath, dtype=str, low_memory=False)
        except (pd.errors.ParserError, UnicodeDecodeError):
            
                df = pd.read_csv(
                   filepath,
                engine="python",
                on_bad_lines="skip",
                skipinitialspace=True,
                dtype=str,
                )
    else:
        df = pd.read_excel(filepath, dtype=str)

    df = df.replace(["NULL", "null", "None", ""], np.nan).infer_objects(copy=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def unique_filepath(folder, filename):
    filename = secure_filename(filename)
    stem, ext = os.path.splitext(filename)
    candidate = os.path.join(folder, filename)
    index = 1
    while os.path.exists(candidate):
        candidate = os.path.join(folder, f"{stem}_{index}{ext}")
        index += 1
    return os.path.basename(candidate), candidate


def clear_module_files(kind):
    folder = module_dir(kind)
    if not os.path.isdir(folder):
        return

    for filename in os.listdir(folder):
        filepath = os.path.join(folder, filename)
        if os.path.isfile(filepath) and allowed(filename):
            if kind == "admission" and looks_like_seat_matrix_filename(filename):
                continue
            os.remove(filepath)


def upload_paths(kind):
    files = {}
    primary_folder = module_dir(kind)
    folders = [primary_folder]
    if kind == "seat_matrix":
        folders.append(module_dir("admission"))

    # Keep the original sample marks file as a fallback only until the user
    # uploads a Student Marks file inside the module.
    has_primary_upload = False
    if os.path.isdir(primary_folder):
        has_primary_upload = any(
            os.path.isfile(os.path.join(primary_folder, name)) and allowed(name)
            for name in os.listdir(primary_folder)
        )
    if kind == "marks" and not has_primary_upload:
        folders.append(app.config["UPLOAD_FOLDER"])

    for folder in folders:
        if not os.path.isdir(folder):
            continue
        for filename in os.listdir(folder):
            filepath = os.path.join(folder, filename)
            if os.path.isfile(filepath) and allowed(filename):
                if kind == "admission" and looks_like_seat_matrix_filename(filename):
                    continue
                if (
                    kind == "seat_matrix"
                    and os.path.abspath(folder) != os.path.abspath(primary_folder)
                    and not looks_like_seat_matrix_filename(filename)
                ):
                    continue
                files[os.path.abspath(filepath)] = (os.path.getmtime(filepath), filename, filepath)
    return [(filename, filepath) for _, filename, filepath in sorted(files.values(), reverse=True)]


def combine_dataframes(items):
    frames = []
    errors = []
    for filename, filepath in items:
        try:
            frame = load_df(filepath)
            frame.insert(0, "_source_file", filename)
            frames.append(frame)
        except Exception as exc:
            errors.append(f"{filename}: {exc}")

    if not frames:
        return None, errors
    return pd.concat(frames, ignore_index=True, sort=False), errors


def file_meta(kind, uploads=None, df=None, errors=None):
    uploads = uploads or []
    errors = errors or []
    latest = max((os.path.getmtime(filepath) for _, filepath in uploads), default=None)
    meta = {
        "kind": kind,
        "label": UPLOAD_LABELS[kind],
        "filename": uploads[0][0] if uploads else None,
        "filenames": [filename for filename, _ in uploads],
        "file_count": len(uploads),
        "uploaded_at": datetime.fromtimestamp(latest).strftime("%d %b %Y, %I:%M %p") if latest else None,
        "rows": 0,
        "columns": [],
        "error": "; ".join(errors) if errors else None,
        "uploaded": bool(uploads and df is not None),
    }
   
    if df is not None:
        meta["rows"] = int(len(df))
        meta["columns"] = list(df.columns)
    return meta

MAX_ANALYSIS_ROWS = 500_000  # adjust to your RAM capacity
def load_uploads():
    dataframes = {}
    files = {}
    for module in UPLOAD_MODULES:
        kind = module["kind"]
        uploads = upload_paths(kind)
        if not uploads:
            files[kind] = file_meta(kind)
            continue

        valid_uploads = []
        errors = []
        for filename, filepath in uploads:
            if file_too_large(filepath):
                size_mb = os.path.getsize(filepath) / (1024 * 1024)
                errors.append(
                    f"{filename}: file too large ({size_mb:.1f} MB). Remove or replace it with a file under {app.config['MAX_UPLOAD_FILE_SIZE'] // (1024*1024)} MB."
                )
            else:
                valid_uploads.append((filename, filepath))

        df, load_errors = combine_dataframes(valid_uploads)
        errors.extend(load_errors)
        if df is not None:
            if len(df) > MAX_ANALYSIS_ROWS:
                flash(
                    f"{UPLOAD_LABELS[kind]}: file has {len(df):,} rows. "
                    f"Analysis uses the first {MAX_ANALYSIS_ROWS:,} rows for performance.",
                    "warning",
                )
                df = df.iloc[:MAX_ANALYSIS_ROWS].copy()
            dataframes[kind] = df
        files[kind] = file_meta(kind, uploads, df, errors)
        for error in errors:
            flash(f"{UPLOAD_LABELS[kind]} could not be read: {error}", "danger")
    return dataframes, files


def find_col(df, candidates=(), contains=()):
    normal = {c.lower().replace(" ", "_"): c for c in df.columns}
    for candidate in candidates:
        key = candidate.lower().replace(" ", "_")
        if key in normal:
            return normal[key]

    if contains:
        for col in df.columns:
            key = col.lower().replace(" ", "_")
            if all(part in key for part in contains):
                return col
    return None


def numeric_series(df, col, default=0):
    if col and col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series([default] * len(df), index=df.index)


def text_col(df, col):
    if col and col in df.columns:
        return df[col].fillna("Unknown").astype(str)
    return pd.Series(["Unknown"] * len(df), index=df.index)


def first_known(series, fallback="Unknown"):
    for value in series:
        if pd.notna(value):
            text = str(value).strip()
            if text and text.lower() != "unknown":
                return text
    return fallback


def joined_known(series, fallback="Unknown"):
    values = []
    seen = set()
    for value in series:
        if pd.isna(value):
            continue
        text = str(value).strip()
        if not text or text.lower() == "unknown":
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        values.append(text)
    return ", ".join(values) if values else fallback


def normalize_programme_name(value):
    if pd.isna(value):
        return ""
    text = str(value).lower()
    text = re.sub(r"effective\s+from\s+\d{4}\s*[-/]\s*\d{4}", " ", text)
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_ou_code(value):
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip()
    if not text:
        return "Unknown"
    code = re.match(r"[A-Za-z0-9]+", text)
    if code:
        return code.group(0).upper()
    code = text.split(":", 1)[0].strip()
    return code.upper() if code else "Unknown"


def ou_clean_name(value):
    """Institution name without the campus / address tail.

    Strips the OU code prefix (before the first ':') and then trims the
    address tail, which starts at the first comma that is immediately
    followed by a non-space character (e.g. ',C.S.J.M. UNIVERSITY CAMPUS
    KANPUR'). Internal commas that have a space after them (e.g.
    ', HUMANITIES') are kept, so e.g.
    'KNSAS: SCHOOL OF ART, HUMANITIES AND SOCIAL SCIENCES,C.S.J.M. ...'
    becomes 'SCHOOL OF ART, HUMANITIES AND SOCIAL SCIENCES'.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if ":" in text:
        text = text.split(":", 1)[1].strip()
    match = re.search(r",(?=\S)", text)
    if match:
        text = text[: match.start()].strip()
    return text


def normalize_status(value):
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    text = text.replace("-", " ")
    return re.sub(r"\s+", " ", text)


def is_filled_admission(value):
    status = normalize_status(value)
    if not status:
        return False
    filled_markers = (
        "admission granted",
        "admitted",
        "enrolled",
        "seat allotted",
        "confirmed",
        "approved",
    )
    blocked_markers = ("cancel", "withdraw", "reject")
    return any(marker in status for marker in filled_markers) and not any(
        marker in status for marker in blocked_markers
    )


def is_paid_payment(value):
    status = normalize_status(value).replace(" ", "")
    return status in {"paid", "success", "successful", "completed", "received"}


def is_unpaid_payment(value):
    status = normalize_status(value)
    compact = status.replace(" ", "")
    return (
        "unpaid" in compact
        or "notpaid" in compact
        or "pending" in status
        or "failed" in status
        or "due" in status
    )


def safe_int(value, default=0):
    try:
        if pd.isna(value):
            return default
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def weighted_total(df, mask=None):
    count_col = find_col(df, ("StudentCount", "student_count", "students", "count", "total_students"))
    weights = numeric_series(df, count_col, 1)
    if mask is None:
        return int(weights.sum()) if len(weights) else 0
    return int(weights[mask.fillna(False)].sum()) if len(weights) else 0


def count_by(df, col, max_items=8, use_student_count=True):
    if not col or col not in df.columns or df.empty:
        return []

    work = df.copy()
    work[col] = work[col].fillna("Unknown").astype(str)
    count_col = find_col(work, ("StudentCount", "student_count", "students", "count", "total_students"))
    if use_student_count and count_col:
        grouped = (
            work.groupby(col)[count_col]
            .apply(lambda s: pd.to_numeric(s, errors="coerce").fillna(0).sum())
            .sort_values(ascending=False)
        )
    else:
        grouped = work[col].value_counts()

    rows = []
    for label, value in grouped.head(max_items).items():
        rows.append({"label": str(label), "value": int(value)})
    return rows


def clean_cell(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.strftime("%Y-%m-%d %H:%M")
    return str(value)


def display_label(value, fallback="Unknown"):
    if pd.isna(value):
        return fallback
    text = str(value).strip()
    return text if text else fallback


def coalesced_label_series(df, columns, fallback="Unknown"):
    labels = pd.Series([fallback] * len(df), index=df.index)
    for col in columns:
        if col and col in df.columns:
            values = text_col(df, col).map(lambda value: display_label(value, fallback))
            labels = labels.where(labels != fallback, values)
    return labels


def preview_payload(df, columns=None, max_rows=DRILLDOWN_ROW_LIMIT, max_columns=DRILLDOWN_COLUMN_LIMIT):
    if df is None or df.empty:
        return {
            "columns": columns or [],
            "rows": [],
            "shown_rows": 0,
            "total_rows": 0,
        }

    if columns is None:
        columns = [
            col
            for col in df.columns
            if col != "_source_file" and not str(col).startswith("_")
        ][:max_columns]
    else:
        columns = [col for col in columns if col in df.columns][:max_columns]

    rows = []
    for record in df[columns].head(max_rows).to_dict(orient="records"):
        rows.append({col: clean_cell(record.get(col)) for col in columns})

    return {
        "columns": columns,
        "rows": rows,
        "shown_rows": len(rows),
        "total_rows": int(len(df)),
    }


def weighted_bucket_items(df, labels, max_items=8):
    if df is None or df.empty or labels is None or labels.empty:
        return [], {}

    work = pd.DataFrame({"_label": labels.map(display_label)}, index=df.index)
    count_col = find_col(df, ("StudentCount", "student_count", "students", "count", "total_students"))
    if count_col:
        work["_weight"] = numeric_series(df, count_col, 1)
    else:
        work["_weight"] = 1

    grouped = work.groupby("_label")["_weight"].sum().sort_values(ascending=False)
    if grouped.empty:
        return [], {}

    items = []
    source_labels = {}
    if len(grouped) > max_items:
        visible = grouped.head(max_items - 1)
        for label, value in visible.items():
            items.append({"label": str(label), "value": int(value)})
            source_labels[str(label)] = [str(label)]
        other_labels = [str(label) for label in grouped.index[max_items - 1 :]]
        items.append({"label": "Other", "value": int(grouped.iloc[max_items - 1 :].sum())})
        source_labels["Other"] = other_labels
    else:
        for label, value in grouped.items():
            items.append({"label": str(label), "value": int(value)})
            source_labels[str(label)] = [str(label)]

    return items, source_labels


def build_bucket_drilldowns(df, labels, items, source_labels=None, columns=None, max_rows=DRILLDOWN_ROW_LIMIT):
    drilldowns = {}
    if df is None or df.empty:
        return drilldowns

    label_values = labels.map(display_label)
    for item in items:
        label = item["label"]
        allowed_labels = set((source_labels or {}).get(label, [label]))
        subset = df[label_values.isin(allowed_labels)]
        payload = preview_payload(subset, columns=columns, max_rows=max_rows)
        payload.update({"label": label, "count": int(item["value"])})
        drilldowns[label] = payload
    return drilldowns


def admission_capacity_status(total_seats, filled):
    pending = max(total_seats - filled, 0) if total_seats else 0
    overfilled = max(filled - total_seats, 0) if total_seats else 0
    if total_seats and overfilled:
        return "Over filled"
    if total_seats and pending == 0:
        return "Filled"
    if total_seats and filled:
        return "In progress"
    if total_seats:
        return "Pending"
    return "Seat matrix missing"


def build_admission_group_payload(admission_work, seat_work, group_col):
    detail_columns = [
        "Programme",
        "OUs",
        "Seats",
        "Applications",
        "Filled",
        "Pending",
        "Paid",
        "Status",
    ]
    if group_col == "_college_label":
        detail_columns.remove("Paid")
        detail_columns.remove("Status")
    if (
        (admission_work is None or admission_work.empty or group_col not in admission_work.columns)
        and (seat_work is None or seat_work.empty or group_col not in seat_work.columns)
    ):
        return [], {}

    if seat_work is not None and not seat_work.empty and group_col in seat_work.columns:
        seat_group = (
            seat_work.groupby([group_col, "_programme_key"], dropna=False)
            .agg(
                programme_name=("_programme_name", first_known),
                programme_code=("_programme_code", first_known),
                ou_code=("_ou_code", first_known),
                ou_display=("_ou_display", first_known),
                ou_count=("_ou_code", "nunique"),
                total_seats=("_total_seats", "sum"),
            )
            .reset_index()
        )
    else:
        seat_group = pd.DataFrame(
            columns=[
                group_col,
                "_programme_key",
                "programme_name",
                "programme_code",
                "ou_code",
                "ou_display",
                "ou_count",
                "total_seats",
            ]
        )

    if admission_work is not None and not admission_work.empty and group_col in admission_work.columns:
        admission_group = (
            admission_work.groupby([group_col, "_programme_key"], dropna=False)
            .agg(
                admission_programme_name=("_programme_name", first_known),
                admission_programme_code=("_programme_code", first_known),
                admission_ou_code=("_ou_code", first_known),
                admission_ou_display=("_ou_display", first_known),
                admission_ou_count=("_ou_code", "nunique"),
                applications=("_programme_name", "count"),
                filled=("_filled", "sum"),
                paid=("_paid_admitted", "sum"),
                unpaid=("_unpaid_admitted", "sum"),
                fee_paid=("_fee_paid", "sum"),
            )
            .reset_index()
        )
    else:
        admission_group = pd.DataFrame(
            columns=[
                group_col,
                "_programme_key",
                "admission_programme_name",
                "admission_programme_code",
                "admission_ou_code",
                "admission_ou_display",
                "admission_ou_count",
                "applications",
                "filled",
                "paid",
                "unpaid",
                "fee_paid",
            ]
        )

    merged = seat_group.merge(admission_group, how="outer", on=[group_col, "_programme_key"])
    if merged.empty:
        return [], {}

    detail_rows = []
    for _, row in merged.iterrows():
        label = display_label(row.get(group_col))
        total_seats = safe_int(row.get("total_seats", 0))
        applications = safe_int(row.get("applications", 0))
        filled = safe_int(row.get("filled", 0))
        pending = max(total_seats - filled, 0) if total_seats else 0
        paid = safe_int(row.get("paid", 0))
        programme_code = first_known(
            [row.get("programme_code"), row.get("admission_programme_code")],
            "",
        )
        programme_name = first_known(
            [row.get("programme_name"), row.get("admission_programme_name")],
            "Unknown Programme",
        )
        programme_label = f"{programme_code} {programme_name}".strip()
        ou_code = first_known([row.get("ou_code"), row.get("admission_ou_code")], "Unknown")
        ou_display = first_known([row.get("ou_display"), row.get("admission_ou_display"), ou_code], "Unknown")
        ou_count = max(
            safe_int(row.get("ou_count", 0)),
            safe_int(row.get("admission_ou_count", 0)),
        )
        # Prefer showing the canonical code:name label for clarity instead
        # of summarising as "N OUs". Use cleaned name when available.
        clean_name = ou_clean_name(ou_display) or ou_display
        if clean_name and clean_name != str(ou_code):
            ou_display_label = f"{ou_code}: {clean_name}"
        else:
            ou_display_label = str(ou_code)

        detail_rows.append(
            {
                "_group_label": label,
                "_value": applications if applications else total_seats,
                "_total_seats": total_seats,
                "_applications": applications,
                "_filled": filled,
                "_pending": pending,
                "_paid": paid,
                "OU": ou_display_label,
                "Programme": programme_label,
                "OUs": ou_display_label,
                "Seats": total_seats,
                "Applications": applications,
                "Filled": filled,
                "Pending": pending,
                "Paid": paid,
                "Status": admission_capacity_status(total_seats, filled),
            }
        )

    detail_rows.sort(
        key=lambda item: (item["_value"], item["_pending"], item["_filled"], item["Programme"]),
        reverse=True,
    )

    summaries = {}
    for row in detail_rows:
        label = row["_group_label"]
        summary = summaries.setdefault(
            label,
            {
                "label": label,
                "total_seats": 0,
                "applications": 0,
                "filled": 0,
                "pending": 0,
                "paid": 0,
                "programmes": 0,
            },
        )
        summary["total_seats"] += row["_total_seats"]
        summary["applications"] += row["_applications"]
        summary["filled"] += row["_filled"]
        summary["pending"] += row["_pending"]
        summary["paid"] += row["_paid"]
        summary["programmes"] += 1

    groups = []
    drilldowns = {}
    for label, summary in summaries.items():
        total_seats = summary["total_seats"]
        filled = summary["filled"]
        value = summary["applications"] if summary["applications"] else total_seats
        summary.update(
            {
                "value": int(value),
                "fill_pct": pct(min(filled, total_seats), total_seats) if total_seats else 0,
                "status": admission_capacity_status(total_seats, filled),
            }
        )
        groups.append(summary)

        matching_rows = [row for row in detail_rows if row["_group_label"] == label]
        visible_rows = [
            {col: row[col] for col in detail_columns}
            for row in matching_rows[:DRILLDOWN_ROW_LIMIT]
        ]
        drilldowns[label] = {
            "label": label,
            "count": int(value),
            "columns": detail_columns,
            "rows": visible_rows,
            "shown_rows": len(visible_rows),
            "total_rows": len(matching_rows),
        }

    groups.sort(
        key=lambda item: (item["value"], item["pending"], item["filled"], item["label"]),
        reverse=True,
    )
    return groups, drilldowns


def build_module_view(df, max_rows=500, max_columns=24, preferred_chart_col=None):
    if df is None or df.empty:
        return {
            "columns": [],
            "rows": [],
            "total_rows": 0,
            "shown_rows": 0,
            "default_chart_col": None,
        }

    all_columns = [
        col
        for col in df.columns
        if col != "_source_file" and not str(col).startswith("_")
    ]
    if preferred_chart_col and preferred_chart_col in all_columns:
        all_columns = [preferred_chart_col] + [col for col in all_columns if col != preferred_chart_col]
    columns = all_columns[:max_columns]
    chart_candidates = []
    for col in columns:
        unique_count = int(df[col].nunique(dropna=True))
        if 1 < unique_count <= 40:
            chart_candidates.append(col)

    preferred_parts = (
        "status",
        "programme",
        "program",
        "college",
        "course",
        "subject",
        "assessment",
        "term",
        "semester",
    )
    default_chart_col = preferred_chart_col if preferred_chart_col in columns else None
    for col in chart_candidates:
        if default_chart_col:
            break
        key = col.lower().replace(" ", "_")
        if any(part in key for part in preferred_parts):
            default_chart_col = col
            break
    if default_chart_col is None and chart_candidates:
        default_chart_col = chart_candidates[0]
    if default_chart_col is None and columns:
        default_chart_col = columns[0]

    rows = []
    for record in df[columns].head(max_rows).to_dict(orient="records"):
        rows.append({col: clean_cell(record.get(col)) for col in columns})

    return {
        "columns": columns,
        "rows": rows,
        "total_rows": int(len(df)),
        "shown_rows": len(rows),
        "default_chart_col": default_chart_col,
    }


def detect_pending_ratio(df):
    if df is None or df.empty:
        return 0

    status_col = find_col(
        df,
        (
            "status",
            "admission_status",
            "registration_status",
            "result_status",
            "practical_status",
            "marks_status",
            "verification_status",
        ),
    )
    pending_words = {
        "pending",
        "incomplete",
        "rejected",
        "not verified",
        "not registered",
        "absent",
        "missing",
        "hold",
        "failed",
    }
    if status_col:
        statuses = text_col(df, status_col).str.strip().str.lower()
        pending = statuses.isin(pending_words) | statuses.str.contains("pending|missing|hold|reject|incomplete", regex=True)
        return min(float(pending.mean()), 1.0)

    marks_col = find_col(df, ("marks_obtained", "marks", "practical_marks", "internal_marks", "obtained_marks"))
    if marks_col:
        return min(float(df[marks_col].isna().mean()), 1.0)

    if len(df.columns):
        missing_cells = int(df.isna().sum().sum())
        total_cells = int(len(df) * len(df.columns))
        return min(missing_cells / total_cells if total_cells else 0, 1.0)
    return 0


def call_gemini(prompt, timeout=12):
    """Call Google Gemini with a single text prompt and return the raw text reply.

    Returns "" if the key is missing or the request fails so callers can fall back.
    """
    if not GEMINI_API_KEY:
        return ""
    url = GEMINI_URL.format(model=GEMINI_MODEL)
    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 256},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(str(part.get("text", "")) for part in parts).strip()
        return text
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
            json.JSONDecodeError, OSError, KeyError, IndexError):
        return ""


def call_local_ai_planner(prompt):
    payload = json.dumps(
        {
            "model": LOCAL_AI_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 90},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        LOCAL_AI_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2.5) as response:
            data = json.loads(response.read().decode("utf-8"))
            text = str(data.get("response", "")).strip()
            return re.sub(r"\s+", " ", text)[:420] if text else ""
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, OSError):
        return ""


def build_ai_plan_for_module(kind, df, meta):
    label = UPLOAD_LABELS[kind].replace(" File", "")
    if df is None or df.empty:
        return {
            "label": label,
            "summary": f"Upload {label} data to generate Gantt and PERT analysis.",
            "model": LOCAL_AI_MODEL,
            "model_active": False,
            "total_days": 0,
            "risk": "Waiting",
            "tasks": [],
        }

    row_count = int(len(df))
    column_count = int(len(df.columns))
    pending_ratio = detect_pending_ratio(df)
    missing_cells = int(df.isna().sum().sum())
    total_cells = max(row_count * column_count, 1)
    missing_ratio = missing_cells / total_cells

    validate_days = min(5, max(1, int(np.ceil(row_count / 25000)) + int(column_count > 30)))
    clean_days = min(6, max(1, int(np.ceil(missing_ratio * 10))))
    graph_days = 2
    action_days = min(8, max(1, int(np.ceil(pending_ratio * 8))))
    review_days = 1 if pending_ratio < 0.2 else 2

    tasks = [
        {
            "id": "A",
            "name": "Upload file",
            "start": 0,
            "duration": 1,
            "depends": [],
            "note": meta["filename"] or "Module file",
        },
        {
            "id": "B",
            "name": "Validate columns",
            "start": 1,
            "duration": validate_days,
            "depends": ["A"],
            "note": f"{column_count} columns, {row_count:,} rows",
        },
        {
            "id": "C",
            "name": "Clean missing data",
            "start": 1 + validate_days,
            "duration": clean_days,
            "depends": ["B"],
            "note": f"{round(missing_ratio * 100, 1)}% blank cells",
        },
        {
            "id": "D",
            "name": "Generate charts and filters",
            "start": 1 + validate_days,
            "duration": graph_days,
            "depends": ["B"],
            "note": "Dynamic graph output",
        },
        {
            "id": "E",
            "name": "Pending analysis",
            "start": 1 + validate_days + max(clean_days, graph_days),
            "duration": action_days,
            "depends": ["C", "D"],
            "note": f"{round(pending_ratio * 100, 1)}% pending risk",
        },
        {
            "id": "F",
            "name": "Finalize module report",
            "start": 1 + validate_days + max(clean_days, graph_days) + action_days,
            "duration": review_days,
            "depends": ["E"],
            "note": "Ready for review",
        },
    ]

    total_days = max(task["start"] + task["duration"] for task in tasks)
    for task in tasks:
        task["end"] = task["start"] + task["duration"]
        task["left_pct"] = round((task["start"] / total_days) * 100, 2) if total_days else 0
        task["width_pct"] = round((task["duration"] / total_days) * 100, 2) if total_days else 0

    if pending_ratio >= 0.35 or missing_ratio >= 0.2:
        risk = "High attention"
    elif pending_ratio >= 0.12 or missing_ratio >= 0.08:
        risk = "Medium attention"
    else:
        risk = "On track"

    summary = (
        f"{label}: {row_count:,} rows analyzed with {round(pending_ratio * 100, 1)}% pending risk "
        f"and {round(missing_ratio * 100, 1)}% missing-cell risk."
    )
    ai_summary = call_local_ai_planner(
        "Create one concise operations plan sentence for a college data dashboard module. "
        f"Module: {label}. Rows: {row_count}. Columns: {column_count}. "
        f"Pending risk: {round(pending_ratio * 100, 1)}%. Missing-cell risk: {round(missing_ratio * 100, 1)}%. "
        f"Overall status: {risk}. Do not mention model names, free plans, APIs, or pricing."
    )

    return {
        "label": label,
        "summary": ai_summary or summary,
        "model": LOCAL_AI_MODEL,
        "model_active": bool(ai_summary),
        "total_days": total_days,
        "risk": risk,
        "tasks": tasks,
    }


def build_ai_plans(dataframes, files):
    return {
        module["kind"]: build_ai_plan_for_module(
            module["kind"],
            dataframes.get(module["kind"]),
            files[module["kind"]],
        )
        for module in UPLOAD_MODULES
    }


def pct(value, total):
    if not total:
        return 0
    return round((value / total) * 100, 1)


def status_label(score, good="Good", warning="Needs attention", danger="Critical"):
    if score >= 85:
        return good
    if score >= 60:
        return warning
    return danger


def empty_marks():
    return {
        "columns": {
            "college": None,
            "college_name": None,
            "programme": None,
            "programme_name": None,
            "subject": None,
            "assessment": None,
            "term": None,
            "marks": None,
        },
        "total_rows": 0,
        "total_students": 0,
        "unique_colleges": 0,
        "unique_programmes": 0,
        "unique_subjects": 0,
        "missing_marks": 0,
        "missing_students": 0,
        "completion_pct": 0,
        "marks_avg": None,
        "programmes": [],
        "colleges": [],
        "assessment_counts": [],
        "programme_counts": [],
        "subject_counts": [],
        "preview": [],
        "preview_columns": [],
    }


def empty_admission():
    return {
        "source": "No separate admission file uploaded",
        "seat_source": "No seat matrix file uploaded",
        "ready_pct": 0,
        "status": "Waiting",
        "items": [],
        "seat_total": 0,
        "filled": 0,
        "pending": 0,
        "fill_pct": 0,
        "programme_total": 0,
        "matched_programmes": 0,
        "unmatched_admissions": 0,
        "overfilled": 0,
        "payment_paid": 0,
        "payment_unpaid": 0,
        "payment_other": 0,
        "payment_pct": 0,
        "payment_amount_paid": 0,
        "payment_items": [],
        "programmes": [],
        "campus_ou_charts": {"KNS Campus": [], "Other College": []},
        "campus_ou_fee_charts": {"KNS Campus": [], "Other College": []},
        "college_groups": [],
        "ou_groups": [],
        "college_drilldowns": {},
        "ou_drilldowns": {},
        "ai_notes": [
            {
                "type": "info",
                "title": "Seat matrix merge",
                "body": "Upload admission and seat matrix files to see programme-wise filled and pending seats.",
            }
        ],
    }


def empty_registration():
    return {
        "source": "No separate registration file uploaded",
        "seat_source": "No seat matrix file uploaded",
        "total": 0,
        "registered": 0,
        "pending": 0,
        "ready_pct": 0,
        "status": "Waiting",
        "items": [],
        "seat_total": 0,
        "seat_pending": 0,
        "programme_total": 0,
        "matched_programmes": 0,
        "unmatched_registrations": 0,
        "programmes": [],
        "preview": [],
        "preview_columns": [],
    }


def empty_result():
    return {
        "source": "No separate result file uploaded",
        "ready": 0,
        "pending": 0,
        "ready_pct": 0,
        "status": "Waiting",
        "items": [],
        "programmes": [],
        "pie_items": [],
        "result_chart": [],
        "drilldowns": {},
        "ou_summary": [],
        "pass": 0,
        "fail": 0,
        "total": 0,
    }


def empty_attendance(label):
    return {
        "source": f"No separate {label} file uploaded",
        "average": 0,
        "low_count": 0,
        "status": "Waiting",
        "items": [],
    }


def empty_practical():
    return {
        "source": "No separate practical mark file uploaded",
        "total": 0,
        "pending": 0,
        "completed": 0,
        "completion_pct": 0,
        "status": "Waiting",
        "items": [],
    }


def build_internal_marks(df):
    if df is None or df.empty:
        return empty_marks()

    college_col = find_col(df, ("CollegeCode", "college_code", "ou_code"))
    college_name_col = find_col(df, ("CollegeName", "college_name", "college"))
    programme_col = find_col(df, ("programme_code", "ProgramCode", "program_code"))
    programme_name_col = find_col(df, ("programme_name", "ProgramName", "program_name"))
    subject_col = find_col(df, ("QpName", "subject", "subject_name", "DisciplineName"))
    assessment_col = find_col(df, ("assessment_id", "assessment", "assessment_type"))
    term_col = find_col(df, ("term", "semester", "sem"))
    marks_col = find_col(df, ("marks_obtained", "marks", "obtained_marks"))
    max_marks_col = find_col(df, ("maximum_marks", "max_marks"))

    total_rows = len(df)
    total_students = weighted_total(df)
    missing_marks_mask = df[marks_col].isna() if marks_col else pd.Series([False] * len(df), index=df.index)
    missing_marks = int(missing_marks_mask.sum())
    missing_students = weighted_total(df, missing_marks_mask)
    completed_rows = max(total_rows - missing_marks, 0)
    completion_pct = pct(completed_rows, total_rows)
    unique_colleges = int(text_col(df, college_col).nunique()) if college_col else 0
    unique_programmes = int(text_col(df, programme_col).nunique()) if programme_col else 0
    unique_subjects = int(text_col(df, subject_col).nunique()) if subject_col else 0

    programme_rows = []
    if programme_col:
        for code, grp in df.groupby(programme_col, dropna=False):
            code_text = "Unknown" if pd.isna(code) else str(code)
            name = code_text
            if programme_name_col and programme_name_col in grp.columns:
                names = grp[programme_name_col].dropna().astype(str)
                if not names.empty:
                    name = names.iloc[0]

            p_missing_mask = (
                grp[marks_col].isna() if marks_col else pd.Series([False] * len(grp), index=grp.index)
            )
            programme_rows.append(
                {
                    "code": code_text,
                    "name": name,
                    "rows": int(len(grp)),
                    "students": weighted_total(grp),
                    "colleges": int(text_col(grp, college_col).nunique()) if college_col else 0,
                    "missing": int(p_missing_mask.sum()),
                    "missing_students": weighted_total(grp, p_missing_mask),
                    "completion": pct(len(grp) - int(p_missing_mask.sum()), len(grp)),
                }
            )
    programme_rows.sort(key=lambda row: row["missing_students"], reverse=True)

    college_rows = []
    if college_col:
        group_cols = [college_col]
        if college_name_col:
            group_cols.append(college_name_col)

        for keys, grp in df.groupby(group_cols, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            code = "Unknown" if pd.isna(keys[0]) else str(keys[0])
            name = code
            if len(keys) > 1:
                name = "Unknown" if pd.isna(keys[1]) else str(keys[1])

            c_missing_mask = (
                grp[marks_col].isna() if marks_col else pd.Series([False] * len(grp), index=grp.index)
            )
            college_rows.append(
                {
                    "code": code,
                    "name": name,
                    "rows": int(len(grp)),
                    "students": weighted_total(grp),
                    "programmes": int(text_col(grp, programme_col).nunique()) if programme_col else 0,
                    "missing": int(c_missing_mask.sum()),
                    "missing_students": weighted_total(grp, c_missing_mask),
                    "completion": pct(len(grp) - int(c_missing_mask.sum()), len(grp)),
                }
            )
    college_rows.sort(key=lambda row: row["missing_students"], reverse=True)

    marks_avg = None
    if marks_col:
        marks = numeric_series(df, marks_col, np.nan).dropna()
        max_marks = numeric_series(df, max_marks_col, np.nan).replace(0, np.nan).infer_objects(copy=False) if max_marks_col else None
        if max_marks_col and max_marks is not None and max_marks.notna().any():
            marks_avg = round(((marks / max_marks.loc[marks.index]) * 100).dropna().mean(), 1)
        elif not marks.empty:
            marks_avg = round(marks.mean(), 1)

    return {
        "columns": {
            "college": college_col,
            "college_name": college_name_col,
            "programme": programme_col,
            "programme_name": programme_name_col,
            "subject": subject_col,
            "assessment": assessment_col,
            "term": term_col,
            "marks": marks_col,
        },
        "total_rows": total_rows,
        "total_students": total_students,
        "unique_colleges": unique_colleges,
        "unique_programmes": unique_programmes,
        "unique_subjects": unique_subjects,
        "missing_marks": missing_marks,
        "missing_students": missing_students,
        "completion_pct": completion_pct,
        "marks_avg": marks_avg,
        "programmes": programme_rows[:12],
        "colleges": college_rows[:12],
        "assessment_counts": count_by(df, assessment_col, 6),
        "programme_counts": count_by(df, programme_col, 8),
        "subject_counts": count_by(df, subject_col, 8),
        "preview": df.head(120).where(pd.notna(df), None).to_dict(orient="records"),
        "preview_columns": list(df.columns[:12]),
    }


def build_admission_seat_matrix(admission_df, seat_df):
    result = {
        "seat_source": "No seat matrix file uploaded",
        "seat_total": 0,
        "filled": 0,
        "pending": 0,
        "fill_pct": 0,
        "programme_total": 0,
        "matched_programmes": 0,
        "unmatched_admissions": 0,
        "overfilled": 0,
        "payment_paid": 0,
        "payment_unpaid": 0,
        "payment_other": 0,
        "payment_pct": 0,
        "payment_amount_paid": 0,
        "payment_items": [],
        "programmes": [],
        "campus_groups": [],
        "course_totals": [],
        "course_pending": [],
        "campus_ou_charts": {"KNS Campus": [], "Other College": []},
        "campus_ou_fee_charts": {"KNS Campus": [], "Other College": []},
        "college_groups": [],
        "ou_groups": [],
        "college_drilldowns": {},
        "ou_drilldowns": {},
        "registration_summary": {"total": 0, "registered": 0, "pending": 0},
        "registration_chart": [],
        "registration_ou_summary": [],
        "ai_notes": [],
    }

    admission_work = pd.DataFrame()
    programme_col = None
    ou_col = None
    status_col = None
    payment_col = None

    if admission_df is not None and not admission_df.empty:
        programme_col = find_col(
            admission_df,
            ("programme_name", "program_name", "course_name", "PROGRAMME NAME"),
            ("programme", "name"),
        )
        programme_code_col = find_col(
            admission_df,
            ("programme_code", "program_code", "course_code", "Programme Code"),
            ("programme", "code"),
        )
        ou_col = find_col(admission_df, ("OU", "ou", "ou_code", "OU Code", "college_code", "CollegeCode"))
        college_name_col = find_col(
            admission_df,
            ("college_name", "CollegeName", "College Name", "college", "College", "institution_name"),
            ("college", "name"),
        )
        college_code_col = find_col(
            admission_df,
            ("college_code", "CollegeCode", "College Code", "institution_code"),
            ("college", "code"),
        )
        status_col = find_col(
            admission_df,
            (
                "admission_status",
                "application_status",
                "enrollment_status",
                "verification_status",
                "status",
            ),
            ("admission", "status"),
        )
        payment_col = find_col(
            admission_df,
            ("payment_status", "fee_payment_status", "PAYMENT STATUS"),
            ("payment", "status"),
        )
        fee_paid_col = find_col(
            admission_df,
            ("admission_fee_paid", "fee_paid", "amount_paid", "ADMISSION FEE PAID"),
        )
        admission_remark_col = find_col(
            admission_df,
            (
                "admission_remark",
                "Admission Remark",
                "Remark",
                "Remarks",
                "fee_remarks",
                "ADMISSION REMARK",
            ),
            ("remark", "admission", "fee"),
        )

        if programme_col:
            admission_work = admission_df.copy()
            admission_work["_programme_name"] = text_col(admission_work, programme_col)
            admission_work["_programme_key"] = admission_work["_programme_name"].map(normalize_programme_name)
            admission_work["_programme_code"] = text_col(admission_work, programme_code_col)
            admission_work["_ou_code"] = text_col(admission_work, ou_col).map(parse_ou_code)
            admission_work["_ou_display"] = text_col(admission_work, ou_col)
            admission_work["_ou_display"] = admission_work["_ou_display"].where(
                admission_work["_ou_display"].str.lower() != "unknown",
                admission_work["_ou_code"],
            )
            admission_work["_college_label"] = coalesced_label_series(
                admission_work,
                (college_name_col, college_code_col, "_ou_code"),
            )
            if status_col:
                admission_work["_filled"] = text_col(admission_work, status_col).map(is_filled_admission)
            else:
                admission_work["_filled"] = True
            if payment_col:
                payment_values = text_col(admission_work, payment_col)
                admission_work["_paid"] = payment_values.map(is_paid_payment)
                admission_work["_unpaid"] = payment_values.map(is_unpaid_payment)
            else:
                admission_work["_paid"] = False
                admission_work["_unpaid"] = False
            admission_work["_paid_admitted"] = admission_work["_paid"] & (admission_work["_filled"] == True)
            admission_work["_unpaid_admitted"] = admission_work["_unpaid"] & (admission_work["_filled"] == True)
            admission_work["_fee_paid"] = numeric_series(admission_work, fee_paid_col, 0)
            admission_work["_fee_paid_admitted"] = admission_work["_fee_paid"].where(
                admission_work["_filled"] == True,
                0,
            )
            admission_work["_admission_remark"] = text_col(admission_work, admission_remark_col)
            admission_work = admission_work[admission_work["_programme_key"] != ""]

            admitted_mask = admission_work["_filled"] == True
            admitted_total = int(admitted_mask.sum())
            paid_total = int(admission_work["_paid_admitted"].sum())
            unpaid_total = int(admission_work["_unpaid_admitted"].sum())
            other_total = max(admitted_total - paid_total - unpaid_total, 0)
            result.update(
                {
                    "payment_paid": paid_total,
                    "payment_unpaid": unpaid_total,
                    "payment_other": other_total,
                    "payment_pct": pct(paid_total, admitted_total),
                    "payment_amount_paid": int(round(admission_work["_fee_paid_admitted"].sum())),
                }
            )
            if paid_total:
                result["payment_items"] = [{"label": "Paid", "value": paid_total}]

    seat_work = pd.DataFrame()
    if seat_df is not None and not seat_df.empty:
        seat_programme_col = find_col(
            seat_df,
            ("programme_name", "program_name", "course_name", "Programme Name"),
            ("programme", "name"),
        )
        seat_code_col = find_col(
            seat_df,
            ("programme_code", "program_code", "course_code", "Programme Code"),
            ("programme", "code"),
        )
        seat_ou_col = find_col(seat_df, ("ou_code", "OU Code", "college_code", "CollegeCode"))
        seat_college_name_col = find_col(
            seat_df,
            ("college_name", "CollegeName", "College Name", "college", "College", "institution_name"),
            ("college", "name"),
        )
        seat_college_code_col = find_col(
            seat_df,
            ("college_code", "CollegeCode", "College Code", "institution_code"),
            ("college", "code"),
        )
        total_seats_col = find_col(
            seat_df,
            ("total_seats", "Total Seats", "seats", "seat_count", "intake"),
            ("total", "seat"),
        )
        major_seats_col = find_col(seat_df, ("major_seats", "Major Seats"), ("major", "seat"))
        minor_seats_col = find_col(seat_df, ("minor_seats", "Minor Seats"), ("minor", "seat"))
        seat_ou_name_col = find_col(seat_df, ("ou_name", "OU Name", "college_name", "College Name"))

        if seat_programme_col:
            seat_work = seat_df.copy()
            seat_work["_programme_name"] = text_col(seat_work, seat_programme_col)
            seat_work["_programme_key"] = seat_work["_programme_name"].map(normalize_programme_name)
            seat_work["_programme_code"] = text_col(seat_work, seat_code_col)
            seat_work["_ou_code"] = text_col(seat_work, seat_ou_col).map(parse_ou_code)
            
            if seat_ou_name_col:
                seat_work["_ou_display"] = text_col(seat_work, seat_ou_col) + " - " + text_col(seat_work, seat_ou_name_col)
            else:
                seat_work["_ou_display"] = text_col(seat_work, seat_ou_col)
                
            seat_work["_ou_display"] = seat_work["_ou_display"].where(
                seat_work["_ou_display"].str.lower() != "unknown",
                seat_work["_ou_code"],
            )
            seat_work["_college_label"] = coalesced_label_series(
                seat_work,
                (seat_college_name_col, seat_college_code_col, "_ou_code"),
            )
            total_seats = numeric_series(seat_work, total_seats_col, 0)
            if not total_seats.sum() and (major_seats_col or minor_seats_col):
                total_seats = numeric_series(seat_work, major_seats_col, 0) + numeric_series(
                    seat_work, minor_seats_col, 0
                )
            seat_work["_total_seats"] = total_seats
            seat_work = seat_work[seat_work["_programme_key"] != ""]

    if admission_work.empty and seat_work.empty:
        result["ai_notes"] = [
            {
                "type": "info",
                "title": "Waiting for data",
                "body": "Upload admission and seat matrix files to generate filled, pending, and payment graphs.",
            }
        ]
        return result

    if not seat_work.empty:
        seat_group = (
            seat_work.groupby(["_programme_key", "_ou_code"], dropna=False)
            .agg(
                programme_name=("_programme_name", first_known),
                programme_code=("_programme_code", first_known),
                ou_code=("_ou_code", first_known),
                ou_display=("_ou_display", first_known),
                ou_count=("_ou_code", "nunique"),
                total_seats=("_total_seats", "sum"),
            )
            .reset_index()
        )
    else:
        seat_group = pd.DataFrame(
            columns=[
                "_programme_key",
                "_ou_code",
                "programme_name",
                "programme_code",
                "ou_code",
                "ou_display",
                "ou_count",
                "total_seats",
            ]
        )

    if not admission_work.empty:
        admission_group = (
            admission_work.groupby(["_programme_key", "_ou_code"], dropna=False)
            .agg(
                admission_programme_name=("_programme_name", first_known),
                admission_programme_code=("_programme_code", first_known),
                admission_ou_code=("_ou_code", first_known),
                admission_ou_display=("_ou_display", first_known),
                admission_ou_count=("_ou_code", "nunique"),
                applications=("_programme_name", "count"),
                filled=("_filled", "sum"),
                paid=("_paid_admitted", "sum"),
                unpaid=("_unpaid_admitted", "sum"),
                fee_paid=("_fee_paid", "sum"),
                fee_paid_admitted=("_fee_paid_admitted", "sum"),
                admission_remark=("_admission_remark", first_known),
            )
            .reset_index()
        )
    else:
        admission_group = pd.DataFrame(
            columns=[
                "_programme_key",
                "_ou_code",
                "admission_programme_name",
                "admission_programme_code",
                "admission_ou_code",
                "admission_ou_display",
                "admission_ou_count",
                "applications",
                "filled",
                "paid",
                "unpaid",
                "fee_paid",
                "fee_paid_admitted",
                "admission_remark",
            ]
        )

    merged = seat_group.merge(
        admission_group,
        how="outer",
        on=["_programme_key", "_ou_code"],
    )
    if merged.empty:
        return result

    rows = []
    for _, row in merged.iterrows():
        total_seats = safe_int(row.get("total_seats", 0))
        filled = safe_int(row.get("filled", 0))
        applications = safe_int(row.get("applications", 0))
        pending = max(total_seats - filled, 0) if total_seats else 0
        overfilled = max(filled - total_seats, 0) if total_seats else 0
        fill_pct = pct(min(filled, total_seats), total_seats) if total_seats else 0
        pending_pct = pct(pending, total_seats) if total_seats else 0
        programme_name = first_known(
            [row.get("programme_name"), row.get("admission_programme_name")],
            "Unknown Programme",
        )
        programme_code = first_known([row.get("programme_code")], "")
        if not programme_code:
            programme_code = first_known([row.get("admission_programme_code")], "")
        ou_code = first_known([row.get("ou_code"), row.get("admission_ou_code")], "Unknown")
        ou_display = first_known([row.get("ou_display"), row.get("admission_ou_display"), ou_code], "Unknown")
        ou_count = max(
            safe_int(row.get("ou_count", 0)),
            safe_int(row.get("admission_ou_count", 0)),
        )
        # Prefer showing the canonical code:name label for clarity instead
        # of summarising as "N OUs". Use cleaned name when available.
        clean_name = ou_clean_name(ou_display) or ou_display
        if clean_name and clean_name != str(ou_code):
            ou_display_label = f"{ou_code}: {clean_name}"
        else:
            ou_display_label = str(ou_code)
        paid = safe_int(row.get("paid", 0))
        unpaid = safe_int(row.get("unpaid", 0))

        if total_seats and overfilled:
            status = "Over filled"
        elif total_seats and pending == 0:
            status = "Filled"
        elif total_seats and filled:
            status = "In progress"
        elif total_seats:
            status = "Pending"
        else:
            status = "Seat matrix missing"

        rows.append(
            {
                "ou_code": ou_code,
                "ou_display": ou_display_label,
                "ou_count": ou_count,
                "programme_code": programme_code,
                "programme_name": programme_name,
                "programme_key": row.get("_programme_key"),
                "total_seats": total_seats,
                "applications": applications,
                "filled": filled,
                "pending": pending,
                "overfilled": overfilled,
                "fill_pct": fill_pct,
                "pending_pct": pending_pct,
                "paid": paid,
                "unpaid": unpaid,
                "payment_pct": pct(paid, applications),
                "fee_paid": safe_int(row.get("fee_paid", 0)),
                "fee_paid_admitted": safe_int(row.get("fee_paid_admitted", 0)),
                "admission_remark": first_known([row.get("admission_remark")], ""),
                "status": status,
            }
        )

    campus_groups = []
    if not seat_work.empty:
        campus_df = seat_work.copy()
        campus_df["_campus_group"] = campus_df["_ou_code"].fillna("Unknown").astype(str).map(
            lambda code: "KNS Campus" if str(code).strip().upper().startswith("KNS") else "Other College"
        )
        campus_groups = [
            {"label": label, "value": int(total)}
            for label, total in campus_df.groupby("_campus_group")["_total_seats"].sum().reset_index().values
        ]
    elif not admission_work.empty:
        campus_df = admission_work.copy()
        campus_df["_campus_group"] = campus_df["_ou_code"].fillna("Unknown").astype(str).map(
            lambda code: "KNS Campus" if str(code).strip().upper().startswith("KNS") else "Other College"
        )
        campus_groups = [
            {"label": label, "value": int(count)}
            for label, count in campus_df.groupby("_campus_group").size().reset_index().values
        ]

    def format_programme_label(row_item):
        if row_item["programme_code"]:
            return f"{row_item['programme_code']}"
        return row_item["programme_name"] or "Unknown Programme"

    course_totals = [
        {"label": format_programme_label(row_item), "value": row_item["applications"]}
        for row_item in rows
        if row_item["applications"] > 0
    ]
    course_pending = [
        {"label": format_programme_label(row_item), "value": row_item["pending"]}
        for row_item in rows
        if row_item["pending"] > 0
    ]
    course_totals.sort(key=lambda item: item["value"], reverse=True)
    course_pending.sort(key=lambda item: item["value"], reverse=True)
    course_totals = course_totals[:10]
    course_pending = course_pending[:10]
    rows.sort(
        key=lambda item: (
            item["applications"] > 0,
            item["pending"],
            item["filled"],
            item["applications"],
        ),
        reverse=True,
    )

    college_groups, college_drilldowns = build_admission_group_payload(
        admission_work,
        seat_work,
        "_college_label",
    )
    ou_groups, ou_drilldowns = build_admission_group_payload(
        admission_work,
        seat_work,
        "_ou_code",
    )

    seat_total = sum(row["total_seats"] for row in rows)
    filled_total = sum(row["filled"] for row in rows)
    pending_total = sum(row["pending"] for row in rows)
    overfilled_total = sum(row["overfilled"] for row in rows)
    matched_programmes = sum(1 for row in rows if row["total_seats"] and row["applications"])
    unmatched_admissions = sum(1 for row in rows if not row["total_seats"] and row["applications"])

    result.update(
        {
            "seat_source": (
                "Admission file merged with seat matrix by programme name."
                if not seat_work.empty
                else "No seat matrix file uploaded; programme capacity cannot be calculated."
            ),
            "seat_total": int(seat_total),
            "filled": int(filled_total),
            "pending": int(pending_total),
            "fill_pct": pct(filled_total, seat_total),
            "programme_total": len(rows),
            "matched_programmes": int(matched_programmes),
            "unmatched_admissions": int(unmatched_admissions),
            "overfilled": int(overfilled_total),
            "programmes": rows[:80],
            "college_groups": college_groups,
            "ou_groups": ou_groups,
            "college_drilldowns": college_drilldowns,
            "ou_drilldowns": ou_drilldowns,
        }
    )

    notes = []
    if seat_total:
        notes.append(
            {
                "type": "info",
                "title": "Seat fill model",
                "body": f"Planner matched {matched_programmes} programmes and found {pending_total:,} pending seats.",
            }
        )
    if unmatched_admissions:
        notes.append(
            {
                "type": "warning",
                "title": "Programme mapping review",
                "body": f"{unmatched_admissions} admission programme groups did not match the seat matrix.",
            }
        )
    if result["payment_unpaid"]:
        notes.append(
            {
                "type": "warning",
                "title": "Payment follow-up",
                "body": f"{result['payment_unpaid']:,} admission records are marked unpaid or pending.",
            }
        )
    if result["payment_paid"] and result["payment_pct"] >= 85:
        notes.append(
            {
                "type": "success",
                "title": "Payment health",
                "body": f"{result['payment_pct']}% of mapped admission records are paid.",
            }
        )
    result["ai_notes"] = notes or [
        {
            "type": "info",
            "title": "Merge ready",
            "body": "Seat and payment summaries are ready from the uploaded files.",
        }
    ]

    # Build overview aggregates for the dashboard overview pie charts
    try:
        campus_summary = {
            "KNS Campus": {"total_seats": 0, "admitted": 0, "fee_paid": 0},
            "Other College": {"total_seats": 0, "admitted": 0, "fee_paid": 0},
        }
        campus_ou_details = {
            "KNS Campus": {},
            "Other College": {},
        }

        # Build a lookup of seats per (programme_key, ou_code) to attribute seats correctly
        seat_lookup = {}
        if not seat_work.empty:
            for (pk, oc), grp in seat_work.groupby(["_programme_key", "_ou_code"], dropna=False):
                key = (pk, str(oc).strip())
                seat_lookup[key] = int(grp["_total_seats"].sum())

        for row_item in rows:
            ou_code = str(row_item.get("ou_code", "")).strip()
            group = "KNS Campus" if ou_code.upper().startswith("KNS") else "Other College"
            # Determine seats for this specific programme in this OU. Prefer seat_work allocation when available.
            programme_key = row_item.get("programme_key")
            seat_for_ou = 0
            if seat_lookup:
                seat_for_ou = int(seat_lookup.get((programme_key, ou_code), 0) or 0)
                # If no per-OU seats found but programme is single-OU, fall back to programme total
                if seat_for_ou == 0 and safe_int(row_item.get("ou_count", 1)) <= 1:
                    seat_for_ou = safe_int(row_item.get("total_seats", 0))
            else:
                seat_for_ou = safe_int(row_item.get("total_seats", 0))

            campus_summary[group]["total_seats"] += seat_for_ou
            campus_summary[group]["admitted"] += safe_int(row_item.get("filled", 0))
            campus_summary[group]["fee_paid"] += safe_int(row_item.get("fee_paid_admitted", 0))
            
            # Build OU-wise details
            if ou_code not in campus_ou_details[group]:
                ou_display_val = str(row_item.get("ou_display") or ou_code).strip()
                # If the display contains multiple OU entries (e.g. "AU01 - .., AU02 - .."),
                # truncate to the first entry so the header shows a single OU only.
                try:
                    matches = list(re.finditer(r"\b[A-Z]{2}\d{2}\b", ou_display_val))
                    if len(matches) > 1:
                        second = matches[1]
                        # cut before the second code, and trim trailing separators
                        ou_display_val = ou_display_val[: max(0, second.start() - 1)].rstrip(', -;:')
                except Exception:
                    pass

                ou_name_val = ou_clean_name(ou_display_val)
                campus_ou_details[group][ou_code] = {
                    "ou_code": ou_code,
                    "ou_display": ou_display_val or ou_code,
                    "ou_name": ou_name_val or ou_code,
                    "course_names": [],
                    "course_rows": {},
                    "total_seats": 0,
                    "applications": 0,
                    "filled": 0,
                    "pending": 0,
                    "fee_paid": 0,
                    "fee_paid_admitted": 0,
                }
            course_name = str(row_item.get("programme_name", "")).strip()
            if course_name and course_name != "Unknown Programme":
                course_names = campus_ou_details[group][ou_code]["course_names"]
                if course_name not in course_names:
                    course_names.append(course_name)
                course_rows = campus_ou_details[group][ou_code]["course_rows"]
                if course_name not in course_rows:
                    course_rows[course_name] = {
                        "programme_name": course_name,
                        "total_seats": 0,
                        "applications": 0,
                        "filled": 0,
                        "pending": 0,
                        "fee_paid": 0,
                        "fee_paid_admitted": 0,
                        "admission_remark": "",
                        "status": "",
                    }
                course_stats = course_rows[course_name]
                course_stats["total_seats"] += seat_for_ou
                course_stats["applications"] += safe_int(row_item.get("applications", 0))
                course_stats["filled"] += safe_int(row_item.get("filled", 0))
                course_stats["pending"] += safe_int(row_item.get("pending", 0))
                course_stats["fee_paid"] += safe_int(row_item.get("fee_paid", 0))
                if not course_stats["admission_remark"]:
                    course_stats["admission_remark"] = str(row_item.get("admission_remark") or "").strip()
                # compute fees paid only for admitted students for this programme/OU
                try:
                    if (
                        admission_work is not None
                        and not admission_work.empty
                        and programme_key
                    ):
                        mask = (
                            admission_work["_programme_key"] == programme_key
                        ) & (
                            admission_work["_ou_code"].fillna("").astype(str).str.strip() == str(ou_code)
                        ) & (admission_work["_filled"] == True)
                        paid_admitted = int(admission_work.loc[mask, "_fee_paid"].sum()) if mask.any() else 0
                    else:
                        paid_admitted = 0
                except Exception:
                    paid_admitted = 0
                course_stats["fee_paid_admitted"] = int(course_stats.get("fee_paid_admitted", 0)) + int(paid_admitted)
                # accumulate admitted-paid at OU level
                campus_ou_details[group][ou_code]["fee_paid_admitted"] = (
                    campus_ou_details[group][ou_code].get("fee_paid_admitted", 0) + int(paid_admitted)
                )
            campus_ou_details[group][ou_code]["total_seats"] += seat_for_ou
            campus_ou_details[group][ou_code]["applications"] += safe_int(row_item.get("applications", 0))
            campus_ou_details[group][ou_code]["filled"] += safe_int(row_item.get("filled", 0))
            campus_ou_details[group][ou_code]["pending"] += safe_int(row_item.get("pending", 0))
            campus_ou_details[group][ou_code]["fee_paid"] += safe_int(row_item.get("fee_paid", 0))

        for group, values in campus_summary.items():
            values["pending"] = max(values["total_seats"] - values["admitted"], 0)
            values["admitted_pct"] = pct(values["admitted"], values["total_seats"])
            values["status"] = admission_capacity_status(values["total_seats"], values["admitted"])
            values["fee_paid"] = int(values.get("fee_paid", 0))

        result["campus_summary"] = [
            {
                "label": group,
                "total_seats": int(values["total_seats"]),
                "admitted": int(values["admitted"]),
                "pending": int(values["pending"]),
                "admitted_pct": int(values["admitted_pct"]),
                "status": values["status"],
                "fee_paid": int(values.get("fee_paid", 0)),
            }
            for group, values in campus_summary.items()
        ]
        result["campus_charts"] = {
            group: [
                {"label": "Admitted", "value": int(values["admitted"])},
                {"label": "Pending", "value": int(values["pending"])},
            ]
            for group, values in campus_summary.items()
        }
        
        # Convert OU details dict to sorted list
        result["campus_ou_details"] = {}
        result["campus_ou_charts"] = {}
        result["campus_ou_fee_charts"] = {}
        for group, ou_dict in campus_ou_details.items():
            ou_list = []
            for ou_item in ou_dict.values():
                course_rows = list(ou_item.get("course_rows", {}).values())
                course_rows.sort(key=lambda x: x["applications"], reverse=True)
                ou_item["course_rows"] = course_rows
                ou_item["admitted_pct"] = pct(ou_item.get("filled", 0), ou_item.get("total_seats", 0))
                ou_item["bar_pct"] = min(max(ou_item["admitted_pct"], 0), 100)
                ou_item["status"] = admission_capacity_status(
                    ou_item.get("total_seats", 0),
                    ou_item.get("filled", 0),
                )
                ou_list.append(ou_item)
            ou_list.sort(key=lambda x: x["applications"], reverse=True)
            result["campus_ou_details"][group] = ou_list
            chart_rows = [
                {
                    "ou_code": item.get("ou_code") or "Unknown",
                    "ou_name": item.get("ou_name") or item.get("ou_code") or "Unknown",
                    "ou_display": item.get("ou_display") or item.get("ou_code") or "Unknown",
                    "total_seats": safe_int(item.get("total_seats", 0)),
                    "filled": safe_int(item.get("filled", 0)),
                    "pending": safe_int(item.get("pending", 0)),
                    "admitted_pct": item.get("admitted_pct", 0),
                    "bar_pct": item.get("bar_pct", 0),
                    "status": item.get("status", "Waiting"),
                }
                for item in ou_list
                if safe_int(item.get("total_seats", 0)) or safe_int(item.get("filled", 0))
            ]
            chart_rows.sort(
                key=lambda item: (
                    item["admitted_pct"],
                    item["filled"],
                    item["total_seats"],
                ),
                reverse=True,
            )
            result["campus_ou_charts"][group] = chart_rows if group == "Other College" else chart_rows[:14]
            fee_rows = []
            max_fee_paid = max(
                (
                    safe_int(item.get("fee_paid_admitted", 0)) or safe_int(item.get("fee_paid", 0))
                    for item in ou_list
                ),
                default=0,
            )
            for item in ou_list:
                fee_paid = safe_int(item.get("fee_paid_admitted", 0)) or safe_int(item.get("fee_paid", 0))
                if not fee_paid:
                    continue
                fee_rows.append(
                    {
                        "ou_code": item.get("ou_code") or "Unknown",
                        "ou_display": item.get("ou_display") or item.get("ou_code") or "Unknown",
                        "fee_paid": fee_paid,
                        "bar_pct": pct(fee_paid, max_fee_paid) if max_fee_paid else 0,
                    }
                )
            fee_rows.sort(key=lambda item: item["fee_paid"], reverse=True)
            result["campus_ou_fee_charts"][group] = fee_rows if group == "Other College" else fee_rows[:14]

        # ---- Registration overview (derived from the admission file) ----
        # A candidate is treated as "registered" when registration fee/payment
        # evidence exists; otherwise the registration is "pending".
        reg_summary = {"total": 0, "registered": 0, "pending": 0}
        reg_chart = []
        reg_ou_summary = []
        try:
            if admission_work is not None and not admission_work.empty:
                reg_date_col = find_col(
                    admission_work,
                    ("registration_payment_date", "REGISTRATION PAYMENT DATE", "reg_payment_date"),
                    ("registration", "payment", "date"),
                )
                reg_amount_col = find_col(
                    admission_work,
                    ("registration_amount_paid", "REGISTRATION AMOUNT PAID", "reg_amount_paid"),
                    ("registration", "amount"),
                )
                reg_no_col = find_col(
                    admission_work,
                    ("registration_number", "REGISTRATION NUMBER", "registration_no", "reg_no"),
                )
                submission_col = find_col(
                    admission_work,
                    ("submission_status", "SUBMISSION STATUS"),
                    ("submission", "status"),
                )

                registered_mask = pd.Series(False, index=admission_work.index)
                if reg_amount_col:
                    registered_mask = registered_mask | (
                        numeric_series(admission_work, reg_amount_col, 0) > 0
                    )
                if reg_date_col:
                    registered_mask = registered_mask | admission_work[reg_date_col].notna()
                if not (reg_amount_col or reg_date_col):
                    # Fall back to submission status / presence of a registration number
                    if submission_col:
                        registered_mask = (
                            text_col(admission_work, submission_col)
                            .map(normalize_status)
                            .isin({"submitted", "registered", "complete", "completed"})
                        )
                    elif reg_no_col:
                        registered_mask = admission_work[reg_no_col].notna()

                total_rows = int(len(admission_work))
                registered_rows = int(registered_mask.sum())
                pending_rows = max(total_rows - registered_rows, 0)
                reg_summary = {
                    "total": total_rows,
                    "registered": registered_rows,
                    "pending": pending_rows,
                }
                reg_chart = [
                    {"label": "Registered", "value": registered_rows},
                    {"label": "Pending", "value": pending_rows},
                ]

                # OU-wise registration breakdown (code + name)
                reg_work = admission_work.copy()
                reg_work["_registered"] = registered_mask
                grouped = reg_work.groupby("_ou_code", dropna=False)
                for ou_code, grp in grouped:
                    display_val = first_known(grp["_ou_display"], str(ou_code))
                    display_val = str(display_val).strip()
                    name_val = ou_clean_name(display_val)
                    total_g = int(len(grp))
                    registered_g = int(grp["_registered"].sum())
                    reg_ou_summary.append(
                        {
                            "code": str(ou_code) if pd.notna(ou_code) else "Unknown",
                            "name": name_val or str(ou_code),
                            "display": display_val or str(ou_code),
                            "total": total_g,
                            "registered": registered_g,
                            "pending": max(total_g - registered_g, 0),
                        }
                    )
                reg_ou_summary.sort(key=lambda x: x["total"], reverse=True)
        except Exception:
            reg_summary = {"total": 0, "registered": 0, "pending": 0}
            reg_chart = []
            reg_ou_summary = []

        result["registration_summary"] = reg_summary
        result["registration_chart"] = reg_chart
        result["registration_ou_summary"] = reg_ou_summary

        result["year_trend"] = build_year_trend_from_admission(admission_work)
    except Exception:
        result["campus_summary"] = []
        result["campus_charts"] = {}
        result["campus_ou_details"] = {}
        result["campus_ou_charts"] = {"KNS Campus": [], "Other College": []}
        result["campus_ou_fee_charts"] = {"KNS Campus": [], "Other College": []}
        result["registration_summary"] = {"total": 0, "registered": 0, "pending": 0}
        result["registration_chart"] = []
        result["registration_ou_summary"] = []
        result["course_totals"] = []
        result["course_pending"] = []
    
     
    return result

# Add this function after build_admission_seat_matrix function

def build_year_trend_from_admission(admission_work):
    """Extract year-over-year trends from admission files"""
    if admission_work is None or admission_work.empty:
        return []
    
    # Look for year/date columns
    year_col = find_col(
        admission_work,
        ("admission_year", "year", "academic_year", "application_year", "session_year"),
        ("year",),
    )
    
    if not year_col:
        return []
    
    # Group by year
    year_trend = []
    for year, grp in admission_work.groupby(year_col, dropna=False):
        year_str = str(year) if pd.notna(year) else "Unknown"
        applications = len(grp)
        filled = int(grp["_filled"].sum()) if "_filled" in grp.columns else 0
        pending = max(applications - filled, 0)
        
        year_trend.append({
            "year": year_str,
            "applications": applications,
            "filled": filled,
            "pending": pending,
        })
    
    return sorted(year_trend, key=lambda x: x["year"])
def build_admission_status(df, seat_df=None):
    admission = empty_admission()
    admission.update(build_admission_seat_matrix(df, seat_df))

    if df is None or df.empty:
        return admission

    mapped = build_internal_marks(df)
    status_col = find_col(
        df,
        (
            "admission_status",
            "application_status",
            "enrollment_status",
            "verification_status",
            "status",
        ),
        ("admission", "status"),
    )

    if status_col:
        items = count_by(df, status_col, 8, use_student_count=True)
        total = weighted_total(df)
        ready_value = weighted_total(df, text_col(df, status_col).map(is_filled_admission))
        ready_pct = pct(ready_value, total)
        source = f"From separate admission file column: {status_col}"
    else:
        required_cols = [
            col
            for col in [
                mapped["columns"]["college"],
                mapped["columns"]["college_name"],
                mapped["columns"]["programme"],
            ]
            if col
        ]
        total = weighted_total(df)
        if required_cols:
            valid_mask = df[required_cols].notna().all(axis=1)
        else:
            valid_mask = pd.Series([False] * len(df), index=df.index)
        ready_value = weighted_total(df, valid_mask)
        ready_pct = pct(ready_value, total)
        items = [
            {"label": "Uploaded and mapped", "value": ready_value},
            {"label": "Needs data review", "value": max(total - ready_value, 0)},
        ]
        source = "Local inference from separate admission file completeness"

    admission.update(
        {
            "source": source,
            "ready_pct": ready_pct,
            "status": status_label(ready_pct, "Ready", "Review needed", "Incomplete"),
            "items": items,
        }
    )
    return admission


def build_registration_seat_matrix(registration_df, seat_df, registered_mask=None):
    result = {
        "seat_source": "No seat matrix file uploaded",
        "seat_total": 0,
        "seat_pending": 0,
        "programme_total": 0,
        "matched_programmes": 0,
        "unmatched_registrations": 0,
        "programmes": [],
    }

    registration_work = pd.DataFrame()
    if registration_df is not None and not registration_df.empty:
        programme_col = find_col(
            registration_df,
            ("programme_name", "program_name", "course_name", "PROGRAMME NAME"),
            ("programme", "name"),
        )
        programme_code_col = find_col(
            registration_df,
            ("programme_code", "program_code", "course_code", "Programme Code"),
            ("programme", "code"),
        )
        ou_col = find_col(registration_df, ("OU", "ou", "ou_code", "OU Code", "college_code", "CollegeCode"))
        if programme_col:
            registration_work = registration_df.copy()
            registration_work["_programme_name"] = text_col(registration_work, programme_col)
            registration_work["_programme_key"] = registration_work["_programme_name"].map(normalize_programme_name)
            registration_work["_programme_code"] = text_col(registration_work, programme_code_col)
            if registration_work["_programme_key"].eq("").any() and programme_code_col:
                fallback_keys = registration_work["_programme_code"].map(lambda value: normalize_programme_name(value) if pd.notna(value) else "")
                registration_work["_programme_key"] = registration_work["_programme_key"].where(
                    registration_work["_programme_key"] != "", fallback_keys
                )
            registration_work["_ou_code"] = text_col(registration_work, ou_col).map(parse_ou_code)
            registration_work["_ou_display"] = text_col(registration_work, ou_col)
            registration_work["_ou_display"] = registration_work["_ou_display"].where(
                registration_work["_ou_display"].str.lower() != "unknown",
                registration_work["_ou_code"],
            )
            if registered_mask is None:
                registration_work["_registered"] = True
            else:
                registration_work["_registered"] = registered_mask.reindex(registration_work.index).fillna(False).astype(bool)
            registration_work = registration_work[registration_work["_programme_key"] != ""]

    seat_work = pd.DataFrame()
    if seat_df is not None and not seat_df.empty:
        seat_programme_col = find_col(
            seat_df,
            ("programme_name", "program_name", "course_name", "Programme Name"),
            ("programme", "name"),
        )
        seat_code_col = find_col(
            seat_df,
            ("programme_code", "program_code", "course_code", "Programme Code"),
            ("programme", "code"),
        )
        seat_ou_col = find_col(seat_df, ("ou_code", "OU Code", "college_code", "CollegeCode"))
        seat_ou_name_col = find_col(seat_df, ("ou_name", "OU Name", "college_name", "College Name"))
        total_seats_col = find_col(
            seat_df,
            ("total_seats", "Total Seats", "seats", "seat_count", "intake"),
            ("total", "seat"),
        )
        major_seats_col = find_col(seat_df, ("major_seats", "Major Seats"), ("major", "seat"))
        minor_seats_col = find_col(seat_df, ("minor_seats", "Minor Seats"), ("minor", "seat"))
        if seat_programme_col:
            seat_work = seat_df.copy()
            seat_work["_programme_name"] = text_col(seat_work, seat_programme_col)
            seat_work["_programme_key"] = seat_work["_programme_name"].map(normalize_programme_name)
            seat_work["_programme_code"] = text_col(seat_work, seat_code_col)
            if seat_work["_programme_key"].eq("").any() and seat_code_col:
                fallback_keys = seat_work["_programme_code"].map(lambda value: normalize_programme_name(value) if pd.notna(value) else "")
                seat_work["_programme_key"] = seat_work["_programme_key"].where(
                    seat_work["_programme_key"] != "", fallback_keys
                )
            seat_work["_ou_code"] = text_col(seat_work, seat_ou_col).map(parse_ou_code)
            if seat_ou_name_col:
                seat_work["_ou_display"] = text_col(seat_work, seat_ou_col) + " - " + text_col(seat_work, seat_ou_name_col)
            else:
                seat_work["_ou_display"] = text_col(seat_work, seat_ou_col)
            seat_work["_ou_display"] = seat_work["_ou_display"].where(
                seat_work["_ou_display"].str.lower() != "unknown",
                seat_work["_ou_code"],
            )
            total_seats = numeric_series(seat_work, total_seats_col, 0)
            if not total_seats.sum() and (major_seats_col or minor_seats_col):
                total_seats = numeric_series(seat_work, major_seats_col, 0) + numeric_series(
                    seat_work, minor_seats_col, 0
                )
            seat_work["_total_seats"] = total_seats
            seat_work = seat_work[seat_work["_programme_key"] != ""]

    if registration_work.empty and seat_work.empty:
        return result

    group_cols = ["_ou_code", "_programme_key"]
    if not seat_work.empty:
        seat_group = (
            seat_work.groupby(group_cols, dropna=False)
            .agg(
                programme_name=("_programme_name", first_known),
                programme_code=("_programme_code", first_known),
                ou_display=("_ou_display", first_known),
                total_seats=("_total_seats", "sum"),
            )
            .reset_index()
        )
    else:
        seat_group = pd.DataFrame(columns=group_cols + ["programme_name", "programme_code", "ou_display", "total_seats"])

    if not registration_work.empty:
        registration_group = (
            registration_work.groupby(group_cols, dropna=False)
            .agg(
                registration_programme_name=("_programme_name", first_known),
                registration_programme_code=("_programme_code", first_known),
                registration_ou_display=("_ou_display", first_known),
                registrations=("_programme_name", "count"),
                registered=("_registered", "sum"),
            )
            .reset_index()
        )
    else:
        registration_group = pd.DataFrame(
            columns=group_cols
            + [
                "registration_programme_name",
                "registration_programme_code",
                "registration_ou_display",
                "registrations",
                "registered",
            ]
        )

    merged = seat_group.merge(registration_group, how="outer", on=group_cols)
    rows = []
    for _, row in merged.iterrows():
        total_seats = safe_int(row.get("total_seats", 0))
        registrations = safe_int(row.get("registrations", 0))
        registered = safe_int(row.get("registered", 0))
        registration_pending = max(registrations - registered, 0)
        seat_pending = max(total_seats - registered, 0) if total_seats else 0
        programme_name = first_known(
            [row.get("programme_name"), row.get("registration_programme_name")],
            "Unknown Programme",
        )
        programme_code = first_known([row.get("programme_code"), row.get("registration_programme_code")], "")
        ou_code = first_known([row.get("_ou_code")], "Unknown")
        ou_display = first_known([row.get("ou_display"), row.get("registration_ou_display"), ou_code], "Unknown")
        if total_seats and registered > total_seats:
            status = "Over registered"
        elif total_seats and seat_pending == 0:
            status = "Full"
        elif total_seats and registered:
            status = "In progress"
        elif total_seats:
            status = "Seats open"
        else:
            status = "Seat matrix missing"

        rows.append(
            {
                "ou_code": ou_code,
                "ou_display": ou_display,
                "programme_code": programme_code,
                "programme_name": programme_name,
                "total_seats": total_seats,
                "registrations": registrations,
                "registered": registered,
                "registration_pending": registration_pending,
                "seat_pending": seat_pending,
                "registered_pct": pct(min(registered, total_seats), total_seats) if total_seats else 0,
                "status": status,
            }
        )

    rows.sort(
        key=lambda item: (
            item["registrations"] > 0,
            item["seat_pending"],
            item["registered"],
            item["registrations"],
        ),
        reverse=True,
    )

    matched_programmes = sum(1 for row in rows if row["total_seats"] and row["registrations"])
    unmatched_registrations = sum(1 for row in rows if not row["total_seats"] and row["registrations"])
    seat_total = sum(row["total_seats"] for row in rows)
    registered_total = sum(row["registered"] for row in rows)
    result.update(
        {
            "seat_source": (
                "Registration file merged with seat matrix by OU and programme name."
                if not seat_work.empty
                else "No seat matrix file uploaded; programme capacity cannot be calculated."
            ),
            "seat_total": int(seat_total),
            "seat_pending": int(max(seat_total - registered_total, 0)) if seat_total else 0,
            "programme_total": len(rows),
            "matched_programmes": int(matched_programmes),
            "unmatched_registrations": int(unmatched_registrations),
            "programmes": rows[:120],
        }
    )
    return result


def build_registration_status(df, seat_df=None):
    if df is None or df.empty:
        return empty_registration()

    status_col = find_col(
        df,
        (
            "registration_status",
            "reg_status",
            "enrollment_status",
            "student_status",
            "status",
        ),
        ("registration", "status"),
    )
    registration_col = find_col(
        df,
        (
            "registration_no",
            "registration_number",
            "reg_no",
            "enrollment_no",
            "enrollment_number",
            "roll_no",
            "roll_number",
            "student_id",
        ),
    )

    total = weighted_total(df)
    drilldowns = {}
    mapped = build_internal_marks(df)
    ou_col = mapped["columns"]["college"] or mapped["columns"]["college_name"]
    prog_col = mapped["columns"]["programme"]
    
    # We want to group by programme and ou
    group_cols = []
    if prog_col: group_cols.append(prog_col)
    if ou_col: group_cols.append(ou_col)
    
    if status_col:
        status_labels = text_col(df, status_col).map(display_label)
        normalized_status = text_col(df, status_col).map(normalize_status)
        items, source_labels = weighted_bucket_items(df, status_labels, 8)
        ready_labels = {
            "registered",
            "complete",
            "completed",
            "verified",
            "active",
            "approved",
            "enrolled",
        }
        ready_mask = normalized_status.isin(ready_labels)
        registered = weighted_total(df, ready_mask)
        source = f"From separate registration file status column: {status_col}"
        
        # Build drilldowns grouped by programme and ou
        for item in items:
            label = item["label"]
            allowed_labels = set(source_labels.get(label, [label]))
            subset = df[status_labels.isin(allowed_labels)]
            
            if group_cols:
                grp = subset.groupby(group_cols, dropna=False).size().reset_index(name='Count')
                drilldowns[label] = {
                    "label": label,
                    "count": int(item["value"]),
                    "columns": group_cols + ["Count"],
                    "rows": grp.to_dict(orient="records"),
                    "shown_rows": len(grp),
                    "total_rows": len(grp)
                }
            else:
                payload = preview_payload(subset)
                payload.update({"label": label, "count": int(item["value"])})
                drilldowns[label] = payload

    elif registration_col:
        ready_mask = df[registration_col].notna()
        registered = weighted_total(df, ready_mask)
        items = [
            {"label": "Registration number present", "value": registered},
            {"label": "Registration pending", "value": max(total - registered, 0)},
        ]
        source = f"Local inference from registration identifier column: {registration_col}"
        
        for idx, (label, mask) in enumerate([("Registration number present", ready_mask), ("Registration pending", ~ready_mask)]):
            subset = df[mask]
            if group_cols:
                grp = subset.groupby(group_cols, dropna=False).size().reset_index(name='Count')
                drilldowns[label] = {
                    "label": label,
                    "count": int(items[idx]["value"]),
                    "columns": group_cols + ["Count"],
                    "rows": grp.to_dict(orient="records"),
                    "shown_rows": len(grp),
                    "total_rows": len(grp)
                }
            else:
                payload = preview_payload(subset)
                payload.update({"label": label, "count": int(items[idx]["value"])})
                drilldowns[label] = payload

    else:
        required_cols = [col for col in [ou_col, prog_col] if col]
        if required_cols:
            ready_mask = df[required_cols].notna().all(axis=1)
            registered = weighted_total(df, ready_mask)
        else:
            registered = 0
            ready_mask = pd.Series([False]*len(df))
        items = [
            {"label": "Mapped records", "value": registered},
            {"label": "Needs registration review", "value": max(total - registered, 0)},
        ]
        source = "Local inference from separate registration file completeness"
        
        for idx, (label, mask) in enumerate([("Mapped records", ready_mask), ("Needs registration review", ~ready_mask)]):
            subset = df[mask]
            if group_cols:
                grp = subset.groupby(group_cols, dropna=False).size().reset_index(name='Count')
                drilldowns[label] = {
                    "label": label,
                    "count": int(items[idx]["value"]),
                    "columns": group_cols + ["Count"],
                    "rows": grp.to_dict(orient="records"),
                    "shown_rows": len(grp),
                    "total_rows": len(grp)
                }
            else:
                payload = preview_payload(subset)
                payload.update({"label": label, "count": int(items[idx]["value"])})
                drilldowns[label] = payload

    pending = max(total - registered, 0)
    ready_pct = pct(registered, total)
    
    pie_items = items  # use same as items for pie
    seat_merge = build_registration_seat_matrix(df, seat_df, ready_mask)
    
    result = {
        "source": source,
        "total": total,
        "registered": registered,
        "pending": pending,
        "ready_pct": ready_pct,
        "status": status_label(ready_pct, "Registered", "Review needed", "Incomplete"),
        "items": items,
        "pie_items": pie_items,
        "drilldowns": drilldowns,
        "preview": df.head(80).where(pd.notna(df), None).to_dict(orient="records"),
        "preview_columns": list(df.columns[:12]),
    }
    result.update(seat_merge)
    return result


def attendance_from_columns(df, employee=False):
    if employee:
        percent_col = (
            find_col(
                df,
                (
                    "employee_attendance_percentage",
                    "employee_attendance_percent",
                    "attendance_percentage",
                    "attendance_percent",
                    "attendance_pct",
                ),
            )
            or find_col(df, contains=("employee", "attendance"))
        )
        present_col = find_col(
            df,
            ("employee_present", "present_days", "present_classes", "present_count", "present"),
        )
        total_col = find_col(
            df,
            ("employee_total", "total_days", "total_classes", "total_count", "total"),
        )
    else:
        percent_col = (
            find_col(
                df,
                (
                    "student_attendance_percentage",
                    "student_attendance_percent",
                    "attendance_percentage",
                    "attendance_percent",
                    "attendance_pct",
                ),
            )
            or find_col(df, contains=("student", "attendance"))
        )
        present_col = find_col(
            df,
            ("student_present", "present_days", "present_classes", "present_count", "present"),
        )
        total_col = find_col(
            df,
            ("student_total", "total_days", "total_classes", "total_count", "total"),
        )

    if percent_col:
        values = numeric_series(df, percent_col, np.nan).dropna()
        if not values.empty:
            average = round(float(values.mean()), 1)
            return {
                "source": f"From separate attendance file column: {percent_col}",
                "average": average,
                "low_count": int((values < 75).sum()),
                "status": status_label(average, "Healthy", "Watch list", "Low"),
                "items": [
                    {"label": "Average attendance", "value": int(round(average))},
                    {"label": "Below 75%", "value": int((values < 75).sum())},
                ],
            }

    if present_col and total_col:
        present = numeric_series(df, present_col, 0).sum()
        total = numeric_series(df, total_col, 0).sum()
        average = pct(present, total)
        return {
            "source": f"From separate attendance file columns: {present_col}, {total_col}",
            "average": average,
            "low_count": 0,
            "status": status_label(average, "Healthy", "Watch list", "Low"),
            "items": [
                {"label": "Present", "value": int(present)},
                {"label": "Total", "value": int(total)},
            ],
        }

    return None


def build_attendance(df, employee=False):
    label = "employee attendance" if employee else "student attendance"
    if df is None or df.empty:
        return empty_attendance(label)

    actual = attendance_from_columns(df, employee=employee)
    if actual:
        return actual

    status_col = find_col(
        df,
        (
            "attendance_status",
            "student_attendance_status",
            "employee_attendance_status",
            "status",
        ),
        ("attendance", "status"),
    )
    if status_col:
        items = count_by(df, status_col, 8, use_student_count=not employee)
        present_labels = {"present", "attended", "regular", "on duty", "available"}
        present = sum(item["value"] for item in items if item["label"].strip().lower() in present_labels)
        total = weighted_total(df)
        average = pct(present, total)
        low_count = max(total - present, 0)
        return {
            "source": f"From separate {label} file status column: {status_col}",
            "average": average,
            "low_count": low_count,
            "status": status_label(average, "Healthy", "Watch list", "Low"),
            "items": items,
        }

    return {
        "source": f"Separate {label} file uploaded, but no attendance percentage, present/total, or status column was detected",
        "average": 0,
        "low_count": int(len(df)),
        "status": "Column missing",
        "items": [],
    }


def programme_result_rows(df, status_col=None, ready_labels=None, max_rows=12):
    programme_col = find_col(df, ("programme_code", "ProgramCode", "program_code"))
    programme_name_col = find_col(df, ("programme_name", "ProgramName", "program_name"))
    if not programme_col:
        return []

    rows = []
    for code, grp in df.groupby(programme_col, dropna=False):
        code_text = "Unknown" if pd.isna(code) else str(code)
        name = code_text
        if programme_name_col and programme_name_col in grp.columns:
            names = grp[programme_name_col].dropna().astype(str)
            if not names.empty:
                name = names.iloc[0]

        students = weighted_total(grp)
        if status_col and ready_labels:
            status = text_col(grp, status_col).map(normalize_status)
            ready_mask = status.isin(ready_labels)
            fail_mask = status.isin({"fail", "failed", "rejected"})
            ready = weighted_total(grp, ready_mask)
            failed = weighted_total(grp, fail_mask)
            pending = max(students - ready - failed, 0)
            completion = pct(ready + failed, students)
        else:
            marks = build_internal_marks(grp)
            pending = marks["missing_students"]
            ready = max(students - pending, 0)
            failed = 0
            completion = marks["completion_pct"]

        rows.append(
            {
                "code": code_text,
                "name": name,
                "students": students,
                "pass": ready,
                "fail": failed,
                "missing_students": pending,
                "completion": completion,
            }
        )
    rows.sort(key=lambda row: row["missing_students"], reverse=True)
    return rows[:max_rows]


def programme_result_drilldown(rows, label, count):
    columns = ["Programme", "Name", "Students", "Pass", "Fail", "Pending", "Completion"]
    visible_rows = [
        {
            "Programme": row["code"],
            "Name": row["name"],
            "Students": row["students"],
            "Pass": row.get("pass", 0),
            "Fail": row.get("fail", 0),
            "Pending": row["missing_students"],
            "Completion": f"{row['completion']}%",
        }
        for row in rows[:DRILLDOWN_ROW_LIMIT]
    ]
    return {
        "label": label,
        "count": int(count),
        "columns": columns,
        "rows": visible_rows,
        "shown_rows": len(visible_rows),
        "total_rows": len(rows),
    }


def result_detail_columns(df):
    preferred = [
        "Enrollment Number",
        "Roll Number",
        "Programme",
        "Semester",
        "Term",
        "CGPA",
        "SGPA",
        "Student Type",
        "Type",
        "Result Status",
    ]
    return [col for col in preferred if col in df.columns]


def merge_result_reference_files(df):
    if df is None or df.empty:
        return df

    enrollment_col = find_col(df, ("enrolment_number", "enrollment_number", "enrollment_no"))
    roll_col = find_col(df, ("roll_number", "roll_no"))
    programme_id_col = find_col(df, ("programme_id", "program_id"))
    if not (enrollment_col or roll_col or programme_id_col):
        return df

    detail_mask = pd.Series([False] * len(df), index=df.index)
    for col in (enrollment_col, roll_col, programme_id_col):
        if col and col in df.columns:
            detail_mask = detail_mask | df[col].notna()
    result_rows = df[detail_mask].copy()
    if result_rows.empty:
        return df

    programme = pd.DataFrame()
    programme_id_ref = find_col(df, ("id", "programme_id"))
    programme_title_col = find_col(
        df,
        ("title_english", "expanded", "programme_name", "program_name", "name"),
    )
    programme_code_col = find_col(df, ("code", "programme_code", "program_code"))
    if programme_id_ref and programme_title_col:
        prog_mask = df[programme_id_ref].notna() & df[programme_title_col].notna()
        if enrollment_col and enrollment_col in df.columns:
            prog_mask = prog_mask & df[enrollment_col].isna()
        programme = df.loc[prog_mask, [programme_id_ref]].copy()
        programme["_programme_key"] = text_col(df.loc[prog_mask], programme_id_ref).str.strip()
        if programme_code_col and programme_code_col in df.columns:
            programme["_programme_code"] = text_col(df.loc[prog_mask], programme_code_col)
        else:
            programme["_programme_code"] = ""
        programme["_programme_name"] = text_col(df.loc[prog_mask], programme_title_col)
        programme = programme.drop_duplicates("_programme_key")

    if programme_id_col and not programme.empty:
        result_rows["_programme_key"] = text_col(result_rows, programme_id_col).str.strip()
        result_rows = result_rows.merge(
            programme[["_programme_key", "_programme_code", "_programme_name"]],
            on="_programme_key",
            how="left",
        )
    else:
        result_rows["_programme_code"] = ""
        result_rows["_programme_name"] = ""

    if "_programme_name" not in result_rows.columns:
        result_rows["_programme_name"] = ""
    if "_programme_code" not in result_rows.columns:
        result_rows["_programme_code"] = ""
    fallback_programme = text_col(result_rows, programme_id_col) if programme_id_col else pd.Series(["Unknown"] * len(result_rows), index=result_rows.index)
    programme_name = result_rows["_programme_name"].fillna("").astype(str).str.strip()
    programme_code = result_rows["_programme_code"].fillna("").astype(str).str.strip()
    result_rows["Programme"] = (programme_code + " - " + programme_name).str.strip(" -")
    result_rows.loc[result_rows["Programme"].eq(""), "Programme"] = fallback_programme
    result_rows["programme_code"] = programme_code.where(programme_code.ne(""), fallback_programme)
    result_rows["programme_name"] = programme_name.where(programme_name.ne(""), result_rows["Programme"])

    ou_student_type = "Unknown"
    ou_prefix_col = find_col(df, ("enrollment_number_code", "enrolment_number_code"))
    ou_student_type_col = find_col(df, ("student_type", "student stype", "student_type_name"))
    if enrollment_col and ou_prefix_col and ou_student_type_col:
        ou_mask = df[ou_prefix_col].notna() & df[ou_student_type_col].notna()
        ou_refs = df.loc[ou_mask, [ou_prefix_col, ou_student_type_col]].dropna().copy()
        if not ou_refs.empty:
            ou_refs["_prefix"] = ou_refs[ou_prefix_col].astype(str).str.strip().str.upper()
            ou_refs["_student_type"] = ou_refs[ou_student_type_col].astype(str).str.strip()
            ou_refs = ou_refs[ou_refs["_prefix"] != ""].drop_duplicates("_prefix")
            prefix_map = dict(zip(ou_refs["_prefix"], ou_refs["_student_type"]))
            prefixes = sorted(prefix_map, key=len, reverse=True)

            def match_student_type(value):
                text = "" if pd.isna(value) else str(value).strip().upper()
                for prefix in prefixes:
                    if text.startswith(prefix):
                        return prefix_map[prefix] or ou_student_type
                return ou_student_type

            result_rows["Student Type"] = result_rows[enrollment_col].map(match_student_type)
        else:
            result_rows["Student Type"] = ou_student_type
    else:
        result_rows["Student Type"] = ou_student_type

    rename_map = {}
    if enrollment_col:
        rename_map[enrollment_col] = "Enrollment Number"
    if roll_col:
        rename_map[roll_col] = "Roll Number"
    term_col = find_col(result_rows, ("term",))
    if term_col:
        rename_map[term_col] = "Term"
        if "Semester" not in result_rows.columns:
            result_rows["Semester"] = result_rows[term_col]
    sgpa_col = find_col(result_rows, ("sgpa",))
    if sgpa_col:
        rename_map[sgpa_col] = "SGPA"
    cgpa_col = find_col(result_rows, ("cgpa",))
    if cgpa_col:
        rename_map[cgpa_col] = "CGPA"
    type_col = find_col(result_rows, ("type", "student_result_type", "result_type"))
    if type_col:
        rename_map[type_col] = "Type"
    result_status_col = find_col(result_rows, ("result_status", "status"))
    if result_status_col:
        rename_map[result_status_col] = "Result Status"
    result_rows = result_rows.rename(columns=rename_map)
    detail_columns = result_detail_columns(result_rows)
    remaining_columns = [
        col
        for col in result_rows.columns
        if col not in detail_columns and not str(col).startswith("_")
    ]
    source_columns = [col for col in ("_source_file",) if col in result_rows.columns]
    return result_rows[source_columns + detail_columns + remaining_columns]


def build_result_status(df):
    if df is None or df.empty:
        return empty_result()

    df = merge_result_reference_files(df)

    status_col = find_col(
        df,
        (
            "result_status",
            "publication_status",
            "publish_status",
            "marks_status",
            "status",
        ),
        ("result", "status"),
    )
    ou_col = find_col(df, ("OU", "ou", "ou_code", "OU Code", "college_code", "CollegeCode"))
    ou_name_col = find_col(df, ("ou_name", "OU Name", "college_name", "CollegeName", "college"))
    
    # Build OU-wise result summary
    ou_summary = []
    if ou_col:
        ou_groups = {}
        for keys, grp in df.groupby(ou_col, dropna=False):
            ou_code = "Unknown" if pd.isna(keys) else str(keys)
            ou_name = ou_code
            if ou_name_col and ou_name_col in df.columns:
                names = grp[ou_name_col].dropna().astype(str)
                if not names.empty:
                    ou_name = names.iloc[0]
            
            students = weighted_total(grp)
            if status_col:
                status = text_col(grp, status_col).map(normalize_status)
                pass_mask = status.isin({"ready", "published", "publish", "complete", "completed", "verified", "pass", "passed"})
                fail_mask = status.isin({"fail", "failed", "rejected"})
                pending_mask = ~(pass_mask | fail_mask)
                pass_count = weighted_total(grp, pass_mask)
                fail_count = weighted_total(grp, fail_mask)
                pending_count = weighted_total(grp, pending_mask)
            else:
                marks = build_internal_marks(grp)
                pass_count = max(marks["total_students"] - marks["missing_students"], 0)
                fail_count = 0
                pending_count = marks["missing_students"]
            completion = pct(pass_count + fail_count, students) if students else 0
            
            ou_groups[ou_code] = {
                "code": ou_code,
                "name": ou_name,
                "students": students,
                "pass": pass_count,
                "fail": fail_count,
                "missing_students": pending_count,
                "completion": completion,
            }
        
        # Convert to sorted list
        ou_summary = sorted(ou_groups.values(), key=lambda x: x["students"], reverse=True)
    
    if status_col:
        status_labels = text_col(df, status_col).map(display_label)
        items, source_labels = weighted_bucket_items(df, status_labels, 8)
        ready_labels = {
            "ready",
            "published",
            "publish",
            "complete",
            "completed",
            "verified",
            "pass",
            "passed",
        }
        fail_labels = {"fail", "failed", "rejected"}
        normalized_status = text_col(df, status_col).map(normalize_status)
        ready = weighted_total(df, normalized_status.isin(ready_labels))
        failed = weighted_total(df, normalized_status.isin(fail_labels))
        total = weighted_total(df)
        pending = max(total - ready - failed, 0)
        ready_pct = pct(ready, total)

        aggregated_pie_items = [
            {"label": "Pass", "value": ready},
            {"label": "Fail", "value": failed},
            {"label": "Pending", "value": pending},
        ]
        bucket_labels = pd.Series(["Pending"] * len(df), index=df.index)
        bucket_labels.loc[normalized_status.isin(ready_labels)] = "Pass"
        bucket_labels.loc[normalized_status.isin(fail_labels)] = "Fail"
        detail_columns = result_detail_columns(df) or None
        
        return {
            "source": f"From separate result file status column: {status_col}",
            "ready": ready,
            "pending": pending,
            "ready_pct": ready_pct,
            "status": status_label(ready_pct, "Ready to publish", "Marks pending", "Result blocked"),
            "items": items,
            "pie_items": aggregated_pie_items,
            "result_chart": aggregated_pie_items,
            "detailed_items": aggregated_pie_items,
            "drilldowns": build_bucket_drilldowns(
                df,
                bucket_labels,
                aggregated_pie_items,
                columns=detail_columns,
                max_rows=len(df),
            ),
            "programmes": programme_result_rows(df, status_col, ready_labels),
            "ou_summary": ou_summary,
            "pass": ready,
            "fail": failed,
            "total": total,
        }

    marks = build_internal_marks(df)
    done = max(marks["total_students"] - marks["missing_students"], 0)
    total = marks["total_students"]
    ready_pct = pct(done, total)
    all_programmes = programme_result_rows(df, max_rows=max(len(df), DRILLDOWN_ROW_LIMIT))
    ready_programmes = [row for row in all_programmes if row["missing_students"] <= 0]
    pending_programmes = [row for row in all_programmes if row["missing_students"] > 0]
    pie_items = [
        {"label": "Ready", "value": done},
        {"label": "Pending", "value": marks["missing_students"]},
    ]
    detail_columns = result_detail_columns(df) or None
    return {
        "source": "From separate result file marks completeness",
        "ready": done,
        "pending": marks["missing_students"],
        "ready_pct": ready_pct,
        "status": status_label(ready_pct, "Ready to publish", "Marks pending", "Result blocked"),
        "items": pie_items,
        "pie_items": pie_items,
        "result_chart": pie_items,
        "drilldowns": {
            "Ready": build_bucket_drilldowns(
                df,
                pd.Series(["Ready"] * len(df), index=df.index),
                [{"label": "Ready", "value": done}],
                columns=detail_columns,
                max_rows=len(df),
            ).get("Ready", programme_result_drilldown(ready_programmes, "Ready", done)),
            "Pending": programme_result_drilldown(pending_programmes, "Pending", marks["missing_students"]),
        },
        "programmes": all_programmes[:12],
        "ou_summary": ou_summary,
        "pass": done,
        "fail": 0,
        "total": total,
    }


def build_result_campus_breakdown(df):
    """Split result data into Campus and College groups for the overview pies.

    Uses the aggregated count columns (Total_Students, Pass_Count, Fail_Count,
    CarryOver/RD/Other status counts) in the result file. Each group exposes a
    Pass/Fail/Pending pie plus an OU-wise table for the click drilldown.
    """
    groups_order = ["Campus", "College"]
    empty = {"groups": [], "data": {}}
    if df is None or getattr(df, "empty", True):
        return empty

    pass_col = find_col(df, ("Pass_Count", "pass_count", "passed", "pass"))
    fail_col = find_col(df, ("Fail_Count", "fail_count", "failed", "fail"))
    # Without explicit pass/fail counts this view is not meaningful.
    if not (pass_col or fail_col):
        return empty

    coll_type_col = find_col(df, ("coll_type", "college_type", "ou_type", "institution_type"))
    ou_col = find_col(df, ("ou_code", "OU Code", "OU", "ou", "college_code", "CollegeCode"))
    ou_name_col = find_col(df, ("ou_name", "OU Name", "college_name", "CollegeName", "college"))
    # Student count for results must come from the result file's own counts
    # (students whose result is generated), NOT the Total_Students / enrolment
    # figure that originates from admission data.
    result_gen_col = find_col(df, ("ResultGenerated", "result_generated", "results_generated"))
    carry_col = find_col(df, ("CarryOver_Count", "carryover_count", "carry_over_count"))
    rd_col = find_col(df, ("RD_Count", "rd_count"))
    other_col = find_col(df, ("Other_Result_Status_Count", "other_result_status_count"))
    prog_code_col = find_col(df, ("programme_code", "program_code", "course_code"))
    prog_name_col = find_col(df, ("programme_name", "program_name", "course_name"))
    term_col = find_col(df, ("term", "semester", "sem"))

    work = df.copy()
    work["_ou_code"] = text_col(work, ou_col).map(parse_ou_code)
    work["_ou_name"] = text_col(work, ou_name_col) if ou_name_col else work["_ou_code"]
    blank = pd.Series([""] * len(work), index=work.index)
    prog_code = text_col(work, prog_code_col).replace("Unknown", "") if prog_code_col else blank
    prog_name = text_col(work, prog_name_col).replace("Unknown", "") if prog_name_col else blank
    work["_prog_label"] = (
        prog_code.astype(str).str.strip() + " " + prog_name.astype(str).str.strip()
    ).str.strip().replace("", "Unknown programme")
    work["_term"] = text_col(work, term_col).str.strip().replace("Unknown", "—") if term_col else "—"
    if coll_type_col:
        work["_group"] = work[coll_type_col].map(
            lambda value: "Campus" if "campus" in normalize_status(value) else "College"
        )
    else:
        # Fallback: KNS-prefixed OU codes are the university campus departments.
        work["_group"] = np.where(
            work["_ou_code"].str.upper().str.startswith("KNS"), "Campus", "College"
        )

    work["_pass"] = numeric_series(work, pass_col, 0)
    work["_fail"] = numeric_series(work, fail_col, 0)
    if carry_col or rd_col or other_col:
        # Pending = generated results that are neither pass nor fail
        # (carry-over, RD, other). Student count = pass + fail + pending, i.e.
        # only students whose result is generated.
        work["_pending"] = (
            numeric_series(work, carry_col, 0)
            + numeric_series(work, rd_col, 0)
            + numeric_series(work, other_col, 0)
        )
        work["_total"] = work["_pass"] + work["_fail"] + work["_pending"]
    elif result_gen_col:
        work["_total"] = numeric_series(work, result_gen_col, 0)
        work["_pending"] = (work["_total"] - work["_pass"] - work["_fail"]).clip(lower=0)
    else:
        work["_pending"] = 0
        work["_total"] = work["_pass"] + work["_fail"]

    data = {}
    present = []
    for group_name in groups_order:
        grp = work[work["_group"] == group_name]
        if grp.empty:
            continue
        present.append(group_name)
        pass_total = int(grp["_pass"].sum())
        fail_total = int(grp["_fail"].sum())
        pending_total = int(grp["_pending"].sum())
        total_students = int(grp["_total"].sum()) or (pass_total + fail_total + pending_total)

        ou_groups = []
        for ou_code, og in grp.groupby("_ou_code", dropna=False):
            names = og["_ou_name"].dropna().astype(str)
            # Keep the complete OU name (including any campus/district tail) so it
            # shows in full in the chart tooltip and drilldown modal.
            ou_name = names.iloc[0].strip() if not names.empty else str(ou_code)
            o_pass = int(og["_pass"].sum())
            o_fail = int(og["_fail"].sum())
            o_pending = int(og["_pending"].sum())
            o_total = int(og["_total"].sum()) or (o_pass + o_fail + o_pending)

            # Programme + term detail rows nested under this OU.
            rows = []
            for (prog_label, term), pg in og.groupby(["_prog_label", "_term"], dropna=False):
                r_pass = int(pg["_pass"].sum())
                r_fail = int(pg["_fail"].sum())
                r_pending = int(pg["_pending"].sum())
                r_total = int(pg["_total"].sum()) or (r_pass + r_fail + r_pending)
                rows.append(
                    {
                        "programme": str(prog_label),
                        "term": str(term),
                        "students": r_total,
                        "pass": r_pass,
                        "fail": r_fail,
                        "pending": r_pending,
                        "pass_pct": pct(r_pass, r_total),
                    }
                )
            def _term_key(value):
                text = str(value).strip()
                return (0, int(text)) if text.isdigit() else (1, text.lower())

            rows.sort(key=lambda row: (row["programme"].lower(), _term_key(row["term"])))

            ou_groups.append(
                {
                    "ou_code": str(ou_code),
                    "ou_name": ou_name,
                    "ou_label": f"{ou_code}: {ou_name}" if ou_name and ou_name != str(ou_code) else str(ou_code),
                    "total": o_total,
                    "pass": o_pass,
                    "fail": o_fail,
                    "pending": o_pending,
                    "pass_pct": pct(o_pass, o_total),
                    "programme_count": len(rows),
                    "rows": rows,
                }
            )
        ou_groups.sort(key=lambda group: group["total"], reverse=True)

        data[group_name] = {
            "label": group_name,
            "total": total_students,
            "pass": pass_total,
            "fail": fail_total,
            "pending": pending_total,
            "ou_count": len(ou_groups),
            "pie_items": [
                {"label": "Pass", "value": pass_total},
                {"label": "Fail", "value": fail_total},
                {"label": "Pending", "value": pending_total},
            ],
            "ou_groups": ou_groups,
        }

    return {"groups": present, "data": data}


def build_practical_from_assessment(df):
    marks = build_internal_marks(df)
    assessment_col = marks["columns"]["assessment"]
    marks_col = marks["columns"]["marks"]
    if not assessment_col:
        return None

    assess = text_col(df, assessment_col).str.upper()
    practical_mask = assess.str.contains("PRI|PRACTICAL|LAB", regex=True, na=False)
    practical_df = df[practical_mask]
    total = weighted_total(practical_df)
    if marks_col and not practical_df.empty:
        pending_mask = practical_df[marks_col].isna()
    else:
        pending_mask = pd.Series([False] * len(practical_df), index=practical_df.index)
    pending = weighted_total(practical_df, pending_mask)
    completed = max(total - pending, 0)
    done_pct = pct(completed, total)

    college_col = marks["columns"]["college_name"] or marks["columns"]["college"]
    items = []
    if not practical_df.empty and college_col:
        work = practical_df.copy()
        work["_pending"] = 0
        count_col = find_col(work, ("StudentCount", "student_count", "students", "count", "total_students"))
        if marks_col:
            work.loc[work[marks_col].isna(), "_pending"] = numeric_series(work, count_col, 1)
        grouped = work.groupby(college_col)["_pending"].sum().sort_values(ascending=False)
        for label, value in grouped.head(5).items():
            items.append({"label": str(label), "value": int(value)})

    return {
        "source": f"From separate practical mark file assessment column: {assessment_col}",
        "total": total,
        "pending": pending,
        "completed": completed,
        "completion_pct": done_pct,
        "status": status_label(done_pct, "Practical marks stable", "Practical mark review needed", "High pending"),
        "items": items,
    }


def build_practical_status(df):
    if df is None or df.empty:
        return empty_practical()

    status_col = find_col(
        df,
        (
            "practical_status",
            "duty_status",
            "examiner_status",
            "lab_status",
            "status",
        ),
        ("duty", "status"),
    )
    if status_col:
        items = count_by(df, status_col, 8, use_student_count=True)
        done_labels = {"completed", "complete", "done", "submitted", "verified", "assigned"}
        completed = sum(item["value"] for item in items if item["label"].strip().lower() in done_labels)
        total = weighted_total(df)
        pending = max(total - completed, 0)
        completion_pct = pct(completed, total)
        return {
            "source": f"From separate practical mark file status column: {status_col}",
            "total": total,
            "pending": pending,
            "completed": completed,
            "completion_pct": completion_pct,
            "status": status_label(completion_pct, "Practical marks stable", "Practical mark review needed", "High pending"),
            "items": items,
        }

    practical = build_practical_from_assessment(df)
    if practical:
        return practical

    return {
        "source": "Separate practical mark file uploaded, but no practical status or assessment column was detected",
        "total": weighted_total(df),
        "pending": weighted_total(df),
        "completed": 0,
        "completion_pct": 0,
        "status": "Column missing",
        "items": [],
    }


def build_notifications(marks, admission, registration, result, student_att, employee_att, practical, files):
    uploaded = [meta for meta in files.values() if meta["uploaded"]]
    missing = [meta["label"] for meta in files.values() if not meta["uploaded"]]

    notes = [
        {
            "type": "success" if uploaded else "info",
            "title": "Separate file upload mode",
            "body": f"{len(uploaded)} of {len(UPLOAD_MODULES)} module files are uploaded.",
        },
        {
            "type": "info",
            "title": "Planner enabled",
            "body": "Each uploaded module is analyzed locally from its own file.",
        },
    ]

    if missing:
        notes.append(
            {
                "type": "warning",
                "title": "Module files pending",
                "body": "Still waiting for: " + ", ".join(missing[:3]) + ("." if len(missing) <= 3 else "..."),
            }
        )

    if marks["missing_marks"] > 0:
        notes.append(
            {
                "type": "danger",
                "title": "Student marks pending",
                "body": f"{marks['missing_marks']} rows have blank marks values in the student marks file.",
            }
        )

    if files["admission"]["uploaded"] and admission["ready_pct"] < 85:
        notes.append(
            {
                "type": "warning",
                "title": "Admission review",
                "body": "The admission file has records that need status or mapping review.",
            }
        )

    if admission["seat_total"] and admission["pending"] > 0:
        notes.append(
            {
                "type": "warning",
                "title": "Admission seats pending",
                "body": f"{admission['pending']:,} seats are pending after merging admission status with the seat matrix.",
            }
        )

    if files["registration"]["uploaded"] and registration["ready_pct"] < 85:
        notes.append(
            {
                "type": "warning",
                "title": "Registration review",
                "body": "The registration file has records missing registration status or identifiers.",
            }
        )

    if files["student_attendance"]["uploaded"] and student_att["average"] < 75:
        notes.append(
            {
                "type": "warning",
                "title": "Student attendance watch",
                "body": f"Student attendance average is {student_att['average']}%.",
            }
        )

    if files["employee_attendance"]["uploaded"] and employee_att["average"] < 80:
        notes.append(
            {
                "type": "warning",
                "title": "Employee attendance watch",
                "body": f"Employee attendance average is {employee_att['average']}%.",
            }
        )

    if files["practical"]["uploaded"] and practical["pending"] > 0:
        notes.append(
            {
                "type": "warning",
                "title": "Practical mark pending",
                "body": f"{practical['pending']:,} practical entries still need mark or duty follow-up.",
            }
        )

    if files["result"]["uploaded"] and result["ready_pct"] >= 90:
        notes.append(
            {
                "type": "success",
                "title": "Result status healthy",
                "body": f"{result['ready_pct']}% of result entries are ready in the result file.",
            }
        )

    return notes[:8]


def build_ai_insights(marks, admission, registration, result, practical, files):
    insights = []
    uploaded_names = [meta["label"].replace(" File", "") for meta in files.values() if meta["uploaded"]]
    if uploaded_names:
        insights.append(
            {
                "title": "Separate files active",
                "body": "Active modules: " + ", ".join(uploaded_names) + ".",
            }
        )
    else:
        insights.append(
            {
                "title": "Waiting for uploads",
                "body": "Upload one file per module to replace empty dashboard states with exact module data.",
            }
        )

    if marks["programmes"]:
        top_programme = marks["programmes"][0]
        insights.append(
            {
                "title": "Highest pending marks programme",
                "body": f"{top_programme['code']} has {top_programme['missing_students']:,} pending student entries.",
            }
        )

    if admission["seat_total"]:
        insights.append(
            {
                "title": "Admission seat matrix",
                "body": f"{admission['filled']:,} of {admission['seat_total']:,} seats are filled; {admission['pending']:,} seats are pending.",
            }
        )

    if admission["payment_unpaid"]:
        insights.append(
            {
                "title": "Admission payment follow-up",
                "body": f"{admission['payment_unpaid']:,} admission records are unpaid or pending in the payment status column.",
            }
        )

    if result["ready_pct"] < 80 and files["result"]["uploaded"]:
        insights.append(
            {
                "title": "Result publishing risk",
                "body": "Result readiness is below 80%. Prioritize pending result records before publishing.",
            }
        )
    elif result["ready_pct"] >= 95 and files["result"]["uploaded"]:
        insights.append(
            {
                "title": "Result publishing window",
                "body": "Result readiness is high. Only exception queues need checking before publishing.",
            }
        )

    if registration["pending"] and files["registration"]["uploaded"]:
        insights.append(
            {
                "title": "Registration pending",
                "body": f"{registration['pending']:,} records still need registration completion or review.",
            }
        )

    if practical["total"]:
        insights.append(
            {
                "title": "Practical mark load",
                "body": f"{practical['completion_pct']}% of practical entries are complete in the practical mark file.",
            }
        )

    insights.append(
        {
            "title": "Recommended file design",
            "body": "Use clear columns like marks_obtained, admission_status, registration_status, registration_no, practical_status, CollegeCode, and programme_code.",
        }
    )
    return insights


def build_payload(dataframes, files):
    marks = build_internal_marks(dataframes.get("marks"))
    admission = build_admission_status(dataframes.get("admission"), dataframes.get("seat_matrix"))
    registration = build_registration_status(dataframes.get("registration"), dataframes.get("seat_matrix"))
    result = build_result_status(dataframes.get("result"))
    result["campus_breakdown"] = build_result_campus_breakdown(dataframes.get("result"))
    student_attendance = build_attendance(dataframes.get("student_attendance"), employee=False)
    employee_attendance = build_attendance(dataframes.get("employee_attendance"), employee=True)
    practical = build_practical_status(dataframes.get("practical"))
    module_data = {}
    for module in UPLOAD_MODULES:
        kind = module["kind"]
        module_df = dataframes.get(kind)
        preferred_chart_col = None
        if kind == "result" and module_df is not None:
            module_df = merge_result_reference_files(module_df)
            preferred_chart_col = "Programme"
        module_data[kind] = build_module_view(module_df, preferred_chart_col=preferred_chart_col)
    ai_plans = build_ai_plans(dataframes, files)

    uploaded_count = sum(1 for meta in files.values() if meta["uploaded"])
    uploaded_file_count = sum(meta["file_count"] for meta in files.values())
    latest_times = [
        os.path.getmtime(filepath)
        for kind in files
        for _, filepath in upload_paths(kind)
    ]
    uploaded_at = (
        datetime.fromtimestamp(max(latest_times)).strftime("%d %b %Y, %I:%M %p")
        if latest_times
        else None
    )

    return {
        "filename": files["marks"]["filename"],
        "uploaded_at": uploaded_at,
        "uploaded_count": uploaded_count,
        "uploaded_file_count": uploaded_file_count,
        "upload_modules": UPLOAD_MODULES,
        "module_data": module_data,
        "ai_plans": ai_plans,
        "ai_model_name": LOCAL_AI_MODEL,
        "files": files,
        "marks": marks,
        "admission": admission,
        "registration": registration,
        "result": result,
        "student_attendance": student_attendance,
        "employee_attendance": employee_attendance,
        "practical": practical,
        "notifications": build_notifications(
            marks,
            admission,
            registration,
            result,
            student_attendance,
            employee_attendance,
            practical,
            files,
        ),
        "ai_insights": build_ai_insights(marks, admission, registration, result, practical, files),
        "schema_columns": files["marks"]["columns"],
    }


def empty_payload():
    files = {module["kind"]: file_meta(module["kind"]) for module in UPLOAD_MODULES}
    return build_payload({}, files)


@app.route("/", methods=["GET", "POST"])
@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("logged_in"):
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if username == DEMO_USER and password == DEMO_PASSWORD:
            session["logged_in"] = True
            session["user"] = username
            flash("Login successful. Welcome to the college command dashboard.", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid username or password. Try admin / admin123.", "danger")

    return render_template("login.html", demo_user=DEMO_USER, demo_password=DEMO_PASSWORD)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    # The dashboard.html template now uses modularized menu CSS/JS for mobile-friendliness
    try:
        dataframes, files = load_uploads()
        payload = build_payload(dataframes, files)
    except Exception as exc:
        flash(f"Could not build dashboard: {exc}", "danger")
        payload = empty_payload()

    response = app.make_response(render_template("dashboard.html", data=payload, user=session.get("user", "admin")))
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


# Columns mirror the admission OU course-details pop-up table on the dashboard.
ADMISSION_REPORT_COLUMNS = [
    "OU",
    "Programme Name",
    "Total Seats",
    "Applications",
    "Filled",
    "Pending",
    "Fees Paid",
    "Status",
]


def build_admission_report_rows(admission_payload):
    """Flatten the campus OU pop-up data into per-campus detail rows for Excel.

    Returns a dict of {group_label: [row, ...]} matching what the dashboard's
    course-details pop-up shows when an OU column is clicked, plus a campus
    summary list. ``group_label`` is "KNS Campus" or "Other College".
    """
    campus_ou_details = admission_payload.get("campus_ou_details") or {}
    detail = {}
    for group, ou_list in campus_ou_details.items():
        rows = []
        for ou_item in ou_list or []:
            ou_label = ou_item.get("ou_display") or ou_item.get("ou_code") or "-"
            course_rows = ou_item.get("course_rows") or [{
                "programme_name": "-",
                "total_seats": ou_item.get("total_seats", 0),
                "applications": ou_item.get("applications", 0),
                "filled": ou_item.get("filled", 0),
                "pending": ou_item.get("pending", 0),
                "fee_paid_admitted": ou_item.get("fee_paid_admitted", 0),
                "fee_paid": ou_item.get("fee_paid", 0),
                "status": ou_item.get("status", ""),
            }]
            for programme in course_rows:
                fee_paid = programme.get("fee_paid_admitted")
                if fee_paid is None:
                    fee_paid = ou_item.get("fee_paid_admitted", programme.get("fee_paid", 0))
                rows.append({
                    "OU": ou_label,
                    "Programme Name": programme.get("programme_name", "-"),
                    "Total Seats": safe_int(programme.get("total_seats", 0)),
                    "Applications": safe_int(programme.get("applications", 0)),
                    "Filled": safe_int(programme.get("filled", 0)),
                    "Pending": safe_int(programme.get("pending", 0)),
                    "Fees Paid": safe_int(fee_paid),
                    "Status": programme.get("status", "") or ou_item.get("status", ""),
                })
        detail[group] = rows

    summary = []
    for item in admission_payload.get("campus_summary") or []:
        summary.append({
            "Campus": item.get("label", ""),
            "Total Seats": safe_int(item.get("total_seats", 0)),
            "Admitted": safe_int(item.get("admitted", 0)),
            "Pending": safe_int(item.get("pending", 0)),
            "Admitted %": safe_int(item.get("admitted_pct", 0)),
            "Fees Paid": safe_int(item.get("fee_paid", 0)),
            "Status": item.get("status", ""),
        })
    return detail, summary


def _autosize_worksheet(worksheet, dataframe):
    """Set sensible column widths based on the content of a DataFrame sheet."""
    for idx, column in enumerate(dataframe.columns, start=1):
        if dataframe.empty:
            longest = len(str(column))
        else:
            longest = max([len(str(column))] + [len(str(v)) for v in dataframe[column].tolist()])
        worksheet.column_dimensions[get_column_letter(idx)].width = min(longest + 2, 60)


@app.route("/download/admission-report")
@login_required
def download_admission_report():
    """Excel download of the admission OU pop-up data.

    Query param ``group`` filters to a single campus chart so the download
    matches the pop-up the user opened on the Overview tab:
      * ``kns``     -> KNS Campus only
      * ``college`` -> Other College only
      * omitted     -> both campuses plus a summary sheet (Admission tab button)
    """
    group = (request.args.get("group") or "").strip().lower()

    try:
        dataframes, files = load_uploads()
        payload = build_payload(dataframes, files)
    except Exception as exc:
        flash(f"Could not build admission report: {exc}", "danger")
        return redirect(url_for("dashboard"))

    detail, summary = build_admission_report_rows(payload.get("admission") or {})
    kns_rows = detail.get("KNS Campus", [])
    college_rows = detail.get("Other College", [])

    if not kns_rows and not college_rows and not summary:
        flash("No admission data to export yet. Upload the admission and seat matrix files first.", "warning")
        return redirect(url_for("dashboard"))

    summary_df = pd.DataFrame(
        summary,
        columns=["Campus", "Total Seats", "Admitted", "Pending", "Admitted %", "Fees Paid", "Status"],
    )
    kns_df = pd.DataFrame(kns_rows, columns=ADMISSION_REPORT_COLUMNS)
    college_df = pd.DataFrame(college_rows, columns=ADMISSION_REPORT_COLUMNS)

    if group == "kns":
        sheets = [("KNS Campus-wise", kns_df)]
        name_part = "kns_campus"
    elif group in {"college", "other", "other college"}:
        sheets = [("College-wise", college_df)]
        name_part = "college"
    else:
        sheets = [
            ("Campus Summary", summary_df),
            ("KNS Campus-wise", kns_df),
            ("College-wise", college_df),
        ]
        name_part = "campus_college"

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for sheet_name, frame in sheets:
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
            _autosize_worksheet(writer.sheets[sheet_name], frame)

    buffer.seek(0)
    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    filename = f"admission_{name_part}_report_{timestamp}.xlsx"
    return send_file(
        buffer,
        as_attachment=True,
        download_name=filename,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.route("/api/voice-query", methods=["POST"])
@login_required
def voice_query():
    """Interpret a spoken transcript with Gemini and answer using the dashboard data.

    Request JSON:  {"transcript": "...", "context": {...compact dashboard numbers...}}
    Response JSON: {"answer": "spoken reply", "section": "admission|results|registration|overview|upload|null"}
    """
    body = request.get_json(silent=True) or {}
    transcript = str(body.get("transcript", "")).strip()
    context = body.get("context") or {}
    if not transcript:
        return jsonify({"answer": "I didn't hear anything. Please try again.", "section": None})

    if not GEMINI_API_KEY:
        return jsonify({
            "answer": "AI voice is not configured. Set the GEMINI_API_KEY environment variable and restart.",
            "section": None,
            "error": "missing_api_key",
        }), 200

    try:
        context_json = json.dumps(context, ensure_ascii=False)[:6000]
    except (TypeError, ValueError):
        context_json = "{}"

    prompt = (
        "You are the voice assistant for a college admission/result/registration dashboard. "
        "Answer the user's spoken question using ONLY the JSON data provided. "
        "Reply with a SINGLE short spoken sentence (no markdown, no lists). "
        "Format large numbers with commas and add 'rupees' for money. "
        "If the data needed is not present, say it is not available. "
        "Also decide which dashboard section best matches the question, choosing one of: "
        "overview, admission, results, registration, upload, or null.\n"
        "Return ONLY a JSON object exactly like: "
        '{\"answer\": \"...\", \"section\": \"admission\"}\n\n'
        f"DASHBOARD DATA (JSON):\n{context_json}\n\n"
        f"USER QUESTION: {transcript}"
    )

    raw = call_gemini(prompt)
    if not raw:
        return jsonify({
            "answer": "Sorry, the AI service did not respond. Please try again.",
            "section": None,
            "error": "no_response",
        }), 200

    # Gemini may wrap JSON in ```json ... ``` fences; strip them and parse.
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    answer, section = raw, None
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            answer = str(parsed.get("answer", "")).strip() or raw
            sec = parsed.get("section")
            valid = {"overview", "admission", "results", "registration", "upload"}
            section = sec if sec in valid else None
        except (json.JSONDecodeError, TypeError):
            answer = cleaned or raw
    else:
        answer = cleaned or raw

    return jsonify({"answer": answer[:600], "section": section})


@app.route("/upload", methods=["POST"])
@login_required
def upload():
    kind = request.form.get("kind", "marks")
    section = MODULE_SECTIONS.get(kind, "upload")
    refresh_url = lambda target: url_for("dashboard", refreshed=int(datetime.now().timestamp())) + f"#{target}"
    if kind not in UPLOAD_LABELS:
        flash("Unknown dashboard upload type.", "danger")
        return redirect(refresh_url("upload"))

    if "file" not in request.files:
        flash("No file selected.", "danger")
        return redirect(refresh_url(section))

    files = [file for file in request.files.getlist("file") if file and file.filename]
    if not files:
        flash(f"Please choose a file for {UPLOAD_LABELS[kind]}.", "danger")
        return redirect(refresh_url(section))

    invalid = [file.filename for file in files if not allowed(file.filename)]
    if invalid:
        flash("Only CSV, XLSX, and XLS files are allowed.", "danger")
        return redirect(refresh_url(section))

    os.makedirs(module_dir(kind), exist_ok=True)
    clear_module_files(kind)
    saved = []
    for file in files:
        filename, filepath = unique_filepath(module_dir(kind), file.filename)
        file.save(filepath)
        saved.append((filename, filepath))

    read_errors = []
    for filename, filepath in saved:
        try:
            load_df(filepath)
        except Exception as exc:
            read_errors.append(f"{filename}: {exc}")
    if read_errors:
        flash(f"Upload saved, but {UPLOAD_LABELS[kind]} could not be read: {'; '.join(read_errors)}", "danger")
        return redirect(refresh_url(section))

    file_word = "files" if len(saved) != 1 else "file"
    flash(f"{UPLOAD_LABELS[kind]} updated with {len(saved)} {file_word}. Output refreshed below.", "success")
    return redirect(refresh_url(section))


if __name__ == "__main__":
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    for module in UPLOAD_MODULES:
        os.makedirs(module_dir(module["kind"]), exist_ok=True)
    app.run(debug=False, host="0.0.0.0", port=8000, use_reloader=False)
