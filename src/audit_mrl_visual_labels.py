"""Manually review MRL eye-state labels in a scrollable Tkinter interface.

Run from any folder with:
    python src/audit_mrl_visual_labels.py

Images are read directly from the ZIP archive in memory. The only output is
the separate reports/mrl_visual_audit.csv file. Existing valid assessments
are preserved and used to resume the same deterministic sample.
"""

import csv
from datetime import datetime
import random
import os
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
import zipfile

from PIL import Image, ImageTk


PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "mrl_metadata.csv"
ZIP_PATH = PROJECT_ROOT / "data" / "original" / "mrlEyes_2018_01.zip"
AUDIT_PATH = PROJECT_ROOT / "reports" / "mrl_visual_audit.csv"

RANDOM_SEED = 42
SAMPLES_PER_STATE = 50
BATCH_SIZE = 20
GRID_COLUMNS = 5
IMAGE_SIZE = (180, 180)

LABEL_NAMES = {"0": "Closed", "1": "Open"}
ASSESSMENTS = {"Correct", "Incorrect", "Uncertain"}
CSV_COLUMNS = ["image_path", "expected_label", "assessment", "action", "recorded_at"]


def choose_sample():
    """Select a reproducible, balanced sample of readable metadata rows."""
    rows_by_state = {"0": [], "1": []}
    with METADATA_PATH.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"image_path", "eye_state_numeric", "readable"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "Metadata CSV is missing required columns: "
                "image_path, eye_state_numeric, readable."
            )

        for line_number, row in enumerate(reader, start=2):
            state = (row.get("eye_state_numeric") or "").strip()
            image_path = (row.get("image_path") or "").strip()
            readable = (row.get("readable") or "").strip().lower()
            if state not in rows_by_state or readable != "yes" or not image_path:
                continue

            filename = PurePathName(image_path)
            fields = filename.rsplit("_", 7)
            if len(fields) != 8 or fields[2] not in ("0", "1"):
                raise ValueError(
                    f"Invalid MRL filename label at metadata row {line_number}: "
                    f"{image_path}"
                )
            if fields[2] != state:
                raise ValueError(
                    f"Filename/metadata eye-state mismatch at row {line_number}: "
                    f"{image_path} has {fields[2]}, metadata has {state}."
                )
            rows_by_state[state].append(
                {"image_path": image_path, "state": state}
            )

    for state, rows in rows_by_state.items():
        if len(rows) < SAMPLES_PER_STATE:
            raise ValueError(
                f"Need {SAMPLES_PER_STATE} readable {LABEL_NAMES[state]} images; "
                f"metadata has {len(rows)}."
            )

    rng = random.Random(RANDOM_SEED)
    sample = []
    for state in ("1", "0"):
        sample.extend(rng.sample(rows_by_state[state], SAMPLES_PER_STATE))
    rng.shuffle(sample)
    return sample


def PurePathName(image_path):
    """Return a ZIP-style path's basename on any operating system."""
    return image_path.replace("\\", "/").rsplit("/", 1)[-1]


def load_existing_assessments(sample):
    """Validate and load prior assessments without altering the audit CSV."""
    if not AUDIT_PATH.exists():
        return {}

    expected_by_path = {
        item["image_path"]: LABEL_NAMES[item["state"]] for item in sample
    }
    assessments = {}
    try:
        with AUDIT_PATH.open("r", newline="", encoding="utf-8-sig") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames != CSV_COLUMNS:
                raise ValueError(
                    "The existing audit CSV has an unexpected header. "
                    "It was left unchanged."
                )

            for line_number, row in enumerate(reader, start=2):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(
                        f"Malformed CSV row {line_number} has an unexpected "
                        "number of fields. The file was left unchanged."
                    )
                image_path = (row.get("image_path") or "").strip()
                expected_label = (row.get("expected_label") or "").strip()
                assessment = (row.get("assessment") or "").strip()
                action = (row.get("action") or "").strip()
                recorded_at = (row.get("recorded_at") or "").strip()

                if image_path not in expected_by_path:
                    raise ValueError(
                        f"Audit CSV row {line_number} is not part of the current "
                        "seed-42 sample. It was left unchanged."
                    )
                if expected_label != expected_by_path[image_path]:
                    raise ValueError(
                        f"Expected label conflict in audit CSV row {line_number}. "
                        "The file was left unchanged."
                    )
                if assessment not in ASSESSMENTS:
                    raise ValueError(
                        f"Invalid assessment in audit CSV row {line_number}. "
                        "The file was left unchanged."
                    )
                if action not in ("Assess", "Skip"):
                    raise ValueError(
                        f"Invalid action in audit CSV row {line_number}. "
                        "The file was left unchanged."
                    )
                if action == "Skip" and assessment != "Uncertain":
                    raise ValueError(
                        f"Skip must be recorded as Uncertain (row {line_number}). "
                        "The file was left unchanged."
                    )
                try:
                    datetime.fromisoformat(recorded_at)
                except ValueError as error:
                    raise ValueError(
                        f"Invalid timestamp in audit CSV row {line_number}. "
                        "The file was left unchanged."
                    ) from error
                if image_path in assessments:
                    raise ValueError(
                        f"Duplicate assessment for {image_path}. "
                        "The file was left unchanged."
                    )

                assessments[image_path] = {
                    "assessment": assessment,
                    "action": action,
                }
    except (OSError, csv.Error) as error:
        raise ValueError(
            f"Could not validate the existing audit CSV: {error}. "
            "The file was left unchanged."
        ) from error

    return assessments


def append_assessment(image_path, expected_label, assessment, action):
    """Append one new result; never rewrite or replace an existing result."""
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "image_path": image_path,
        "expected_label": expected_label,
        "assessment": assessment,
        "action": action,
        "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }

    try:
        try:
            csv_file = AUDIT_PATH.open("x", newline="", encoding="utf-8")
            write_header = True
        except FileExistsError:
            csv_file = AUDIT_PATH.open("a", newline="", encoding="utf-8")
            write_header = False

        with csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
            csv_file.flush()
            os.fsync(csv_file.fileno())
    except OSError as error:
        raise OSError(f"Could not save audit result to {AUDIT_PATH}: {error}") from error


class ScrollableFrame(ttk.Frame):
    """A frame whose contents can be scrolled vertically and horizontally."""

    def __init__(self, parent):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        self.vertical = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.horizontal = ttk.Scrollbar(
            self, orient="horizontal", command=self.canvas.xview
        )
        self.content = ttk.Frame(self.canvas)
        self.window_id = self.canvas.create_window(
            (0, 0), window=self.content, anchor="nw"
        )
        self.canvas.configure(
            yscrollcommand=self.vertical.set,
            xscrollcommand=self.horizontal.set,
        )

        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vertical.grid(row=0, column=1, sticky="ns")
        self.horizontal.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.content.bind("<Configure>", self._update_scroll_region)
        self.canvas.bind("<Configure>", self._fit_width)
        self.canvas.bind_all("<MouseWheel>", self._mouse_wheel)

    def _update_scroll_region(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _fit_width(self, event):
        self.canvas.itemconfigure(self.window_id, width=max(event.width, self.content.winfo_reqwidth()))

    def _mouse_wheel(self, event):
        if self.winfo_ismapped():
            self.canvas.yview_scroll(int(-event.delta / 120), "units")


class VisualAuditApp:
    def __init__(self, root, sample, archive, saved_assessments):
        self.root = root
        self.sample = sample
        self.archive = archive
        self.saved = saved_assessments
        self.batch_index = 0
        self.photo_images = []

        root.title("MRL Visual Label Audit")
        root.geometry("1280x900")
        root.minsize(800, 600)
        root.protocol("WM_DELETE_WINDOW", self.close)

        toolbar = ttk.Frame(root, padding=(10, 8))
        toolbar.pack(fill="x")
        self.progress = ttk.Label(toolbar, font=("Segoe UI", 12, "bold"))
        self.progress.pack(side="left")
        self.summary = ttk.Label(toolbar)
        self.summary.pack(side="left", padx=(18, 0))
        self.batch_label = ttk.Label(toolbar)
        self.batch_label.pack(side="right")

        self.scroller = ScrollableFrame(root)
        self.scroller.pack(fill="both", expand=True, padx=8, pady=4)

        navigation = ttk.Frame(root, padding=8)
        navigation.pack(fill="x")
        self.previous_button = ttk.Button(
            navigation, text="Previous batch", command=self.previous_batch
        )
        self.previous_button.pack(side="left")
        self.next_button = ttk.Button(
            navigation, text="Next batch", command=self.next_batch
        )
        self.next_button.pack(side="right")

        self.show_batch()

    def show_batch(self):
        for child in self.scroller.content.winfo_children():
            child.destroy()
        self.photo_images.clear()

        start = self.batch_index * BATCH_SIZE
        stop = min(start + BATCH_SIZE, len(self.sample))
        self.batch_label.configure(
            text=f"Batch {self.batch_index + 1} of {len(self.sample) // BATCH_SIZE}"
        )
        self.previous_button.configure(state="normal" if self.batch_index else "disabled")
        self.next_button.configure(
            state="normal" if stop < len(self.sample) else "disabled"
        )

        for index in range(start, stop):
            item = self.sample[index]
            self._add_card(index, item)

        self._update_status()
        self.scroller.canvas.yview_moveto(0)
        self.scroller.canvas.xview_moveto(0)

    def _add_card(self, index, item):
        image_path = item["image_path"]
        expected_label = LABEL_NAMES[item["state"]]
        card = ttk.LabelFrame(
            self.scroller.content,
            text=f"Image {index + 1} of {len(self.sample)}",
            padding=7,
        )
        row, column = divmod(index % BATCH_SIZE, GRID_COLUMNS)
        card.grid(row=row, column=column, padx=6, pady=6, sticky="nsew")
        self.scroller.content.columnconfigure(column, weight=1)

        image_read_error = None
        try:
            with self.archive.open(image_path, "r") as image_stream:
                with Image.open(image_stream) as image:
                    image.load()
                    preview = image.convert("L")
                    scale = min(
                        IMAGE_SIZE[0] / preview.width,
                        IMAGE_SIZE[1] / preview.height,
                    )
                    display_size = (
                        max(1, round(preview.width * scale)),
                        max(1, round(preview.height * scale)),
                    )
                    preview = preview.resize(
                        display_size, Image.Resampling.LANCZOS
                    )
                    canvas_image = Image.new("L", IMAGE_SIZE, color=32)
                    offset = (
                        (IMAGE_SIZE[0] - display_size[0]) // 2,
                        (IMAGE_SIZE[1] - display_size[1]) // 2,
                    )
                    canvas_image.paste(preview, offset)
                    preview = canvas_image
                    photo = ImageTk.PhotoImage(preview)
            self.photo_images.append(photo)
            image_label = ttk.Label(card, image=photo)
            image_label.pack(pady=(0, 5))
        except (KeyError, OSError, ValueError, zipfile.BadZipFile) as error:
            image_read_error = error
            image_label = ttk.Label(
                card,
                text=f"Image could not be read:\n{error}",
                wraplength=190,
                foreground="red",
            )
            image_label.pack(pady=(0, 5))

        ttk.Label(
            card,
            text=PurePathName(image_path),
            wraplength=205,
            justify="center",
        ).pack(fill="x")
        ttk.Label(card, text=f"Expected: {expected_label}").pack(pady=(3, 5))

        prior = self.saved.get(image_path)
        if prior:
            suffix = " (Skip)" if prior["action"] == "Skip" else ""
            ttk.Label(
                card,
                text=f"Saved: {prior['assessment']}{suffix}",
                foreground="darkgreen",
            ).pack(pady=3)
            return

        controls = ttk.Frame(card)
        controls.pack(fill="x")
        if image_read_error is None:
            for assessment in ("Correct", "Incorrect", "Uncertain"):
                ttk.Button(
                    controls,
                    text=assessment,
                    command=lambda value=assessment: self.record(
                        item, value, "Assess"
                    ),
                ).pack(fill="x", pady=1)
        else:
            ttk.Label(
                controls,
                text="Only Skip is available because the image could not be read.",
                wraplength=205,
                foreground="red",
            ).pack(fill="x", pady=2)
        ttk.Button(
            controls,
            text="Skip (save as Uncertain)",
            command=lambda: self.record(item, "Uncertain", "Skip"),
        ).pack(fill="x", pady=(4, 1))

    def record(self, item, assessment, action):
        image_path = item["image_path"]
        if image_path in self.saved:
            return
        try:
            append_assessment(
                image_path,
                LABEL_NAMES[item["state"]],
                assessment,
                action,
            )
        except OSError as error:
            messagebox.showerror("Save failed", str(error), parent=self.root)
            return

        self.saved[image_path] = {"assessment": assessment, "action": action}
        self.show_batch()

    def _update_status(self):
        first_image = self.batch_index * BATCH_SIZE + 1
        last_image = min(first_image + BATCH_SIZE - 1, len(self.sample))
        complete = len(self.saved)
        self.progress.configure(
            text=(
                f"Batch {self.batch_index + 1} of "
                f"{len(self.sample) // BATCH_SIZE} — "
                f"Images {first_image}–{last_image} of {len(self.sample)}"
            )
        )
        self.summary.configure(
            text=f"Assessed: {complete} of {len(self.sample)}"
        )

    def previous_batch(self):
        if self.batch_index > 0:
            self.batch_index -= 1
            self.show_batch()

    def next_batch(self):
        if (self.batch_index + 1) * BATCH_SIZE < len(self.sample):
            self.batch_index += 1
            self.show_batch()

    def close(self):
        try:
            self.archive.close()
        finally:
            self.root.destroy()


def main():
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Metadata CSV was not found: {METADATA_PATH}")
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Dataset ZIP was not found: {ZIP_PATH}")

    sample = choose_sample()
    existing = load_existing_assessments(sample)

    # zipfile handles ZIP64 directory records and member streams when reading.
    archive = zipfile.ZipFile(ZIP_PATH, mode="r", allowZip64=True)
    try:
        available_names = set(archive.namelist())
        missing = [item["image_path"] for item in sample if item["image_path"] not in available_names]
        if missing:
            raise FileNotFoundError(
                "Sample image path is missing from the ZIP: " + missing[0]
            )

        root = tk.Tk()
        VisualAuditApp(root, sample, archive, existing)
        root.mainloop()
    except Exception:
        archive.close()
        raise


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        try:
            messagebox.showerror("MRL visual audit", str(error))
        except tk.TclError:
            print(f"MRL visual audit error: {error}")
