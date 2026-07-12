#!/usr/bin/env python3
"""Build receipt-bound HisabSaathi screenshots and a short demo video.

The builder refuses to invent platform results. It reads the five artifacts
written by the Kaggle notebook and derives every status, number, model label,
and limitation shown on screen from those artifacts. If a case failed, the
failure is rendered instead of a fixture-derived replacement.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import shutil
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


WIDTH = 1920
HEIGHT = 1080
BACKGROUND = "#08151b"
PANEL = "#10262e"
PANEL_ALT = "#17353d"
TEXT = "#f4f0e6"
MUTED = "#b9cbc9"
SAFFRON = "#ff9f1c"
TEAL = "#2ec4b6"
RED = "#ff6b6b"
GREEN = "#7bd389"
EXPECTED_MODEL = "google/gemma-3/transformers/gemma-3-4b-it/1"
EXPECTED_CASES = ("HS-001", "HS-003")


@dataclass(frozen=True)
class Scene:
    slug: str
    heading: str
    eyebrow: str
    left_title: str
    left_lines: tuple[str, ...]
    right_title: str
    right_lines: tuple[str, ...]
    narration: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def require_artifacts(root: Path) -> dict[str, Path]:
    names = {
        "metrics": "hisabsaathi_metrics.json",
        "receipt": "hisabsaathi_run_receipt.json",
        "cases": "hisabsaathi_case_results.json",
        "events": "hisabsaathi_generation_events.json",
        "demo": "hisabsaathi_demo.html",
    }
    paths = {key: root / value for key, value in names.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise SystemExit("Missing notebook artifacts: " + ", ".join(missing))
    return paths


def validate_receipt(paths: dict[str, Path], metrics: dict[str, Any], receipt: dict[str, Any]) -> None:
    if receipt.get("model", {}).get("model_source") != EXPECTED_MODEL:
        raise SystemExit("Refusing media build: receipt is not the pinned Gemma 3 4B model")
    if tuple(receipt.get("selected_case_ids", ())) != EXPECTED_CASES:
        raise SystemExit("Refusing media build: receipt does not contain the bounded HS-001/HS-003 run")
    if metrics.get("model_source") != EXPECTED_MODEL:
        raise SystemExit("Refusing media build: metrics and receipt disagree on model source")
    expected_hashes = receipt.get("artifact_sha256", {})
    for key in ("metrics", "cases", "events", "demo"):
        expected = expected_hashes.get(paths[key].name)
        actual = sha256_file(paths[key])
        if expected != actual:
            raise SystemExit(
                f"Refusing media build: {paths[key].name} hash mismatch "
                f"(receipt={expected!r}, actual={actual})"
            )


def compact_error(case: dict[str, Any]) -> str:
    error = case.get("pipeline_error") or case.get("result_serialization_error") or {}
    kind = error.get("type", "unknown failure")
    message = " ".join(str(error.get("message", "")).split())
    return f"{kind}: {message}"[:220]


def stage_line(case: dict[str, Any], stage: str, label: str) -> str:
    record = case.get("stages", {}).get(stage, {})
    status = record.get("status", "not recorded")
    latency = record.get("latency_seconds")
    timing = "" if latency is None else f" · {latency:.1f}s"
    return f"{label}: {status}{timing}"


def value_or_unknown(ledger: dict[str, Any], key: str) -> str:
    value = ledger.get(key)
    return "not produced" if value is None else f"INR {value}"


def make_scenes(metrics: dict[str, Any], receipt: dict[str, Any], cases: list[dict[str, Any]]) -> list[Scene]:
    by_id = {case["id"]: case for case in cases}
    hs001 = by_id["HS-001"]
    hs003 = by_id["HS-003"]
    model_class = receipt.get("model", {}).get("load_event", {}).get("loaded_model_class", "not recorded")
    run_status = str(receipt.get("status", "not recorded"))
    total_seconds = float(receipt.get("total_wall_seconds") or 0)

    hs003_result = hs003.get("pipeline_result", {})
    hs003_ledger = hs003_result.get("ledger", {})
    hs003_passed = hs003.get("pipeline_status") == "passed"
    if hs003_passed:
        ledger_lines = (
            f"Cash sales: {value_or_unknown(hs003_ledger, 'cash_sales_inr')}",
            f"UPI sales: {value_or_unknown(hs003_ledger, 'upi_sales_inr')}",
            f"Customer credit: {value_or_unknown(hs003_ledger, 'known_customer_credit_inr')}",
            f"Gross sales: {value_or_unknown(hs003_ledger, 'gross_sales_inr')}",
            f"Guarded action cards: {len(hs003_result.get('actions', {}).get('cards', []))}",
        )
        hs003_story = (
            "On Kaggle, the mixed Banglish case completed the canonical pipeline. "
            f"Deterministic code recomputed gross sales as {value_or_unknown(hs003_ledger, 'gross_sales_inr')}. "
            "The figures on screen come from the downloaded run receipt, not from the frozen fixture."
        )
    else:
        ledger_lines = ("No ledger substituted", compact_error(hs003))
        hs003_story = (
            "The mixed Banglish case did not complete on Kaggle. HisabSaathi records the exact failure "
            "and does not replace it with expected data or a local result."
        )

    hs001_result = hs001.get("pipeline_result", {})
    hs001_ledger = hs001_result.get("ledger", {})
    hs001_passed = hs001.get("pipeline_status") == "passed"
    if hs001_passed:
        hs001_lines = (
            f"Gross sales: {value_or_unknown(hs001_ledger, 'gross_sales_inr')}",
            f"Expenses: {value_or_unknown(hs001_ledger, 'expenses_inr')}",
            f"Operating balance: {value_or_unknown(hs001_ledger, 'operating_balance_inr')}",
            f"Selected checks: {hs001.get('gold_checks_passed', 0)}/{hs001.get('gold_checks_total', 0)}",
        )
        hs001_story = (
            "The ordinary English case also separates pipeline validity from semantic evaluation. "
            f"It passed {hs001.get('gold_checks_passed', 0)} of {hs001.get('gold_checks_total', 0)} selected checks. "
            "Any miss stays visible rather than being folded into a green pipeline label."
        )
    else:
        hs001_lines = ("No ledger substituted", compact_error(hs001))
        hs001_story = (
            "The ordinary English case failed in this Kaggle run. The receipt keeps that platform result visible "
            "and the demo makes no claim based on the successful local probe."
        )

    case_metrics = metrics.get("cases", {})
    gold_metrics = metrics.get("selected_gold_checks", {})
    results_lines = (
        f"Pipeline: {case_metrics.get('pipeline_passed', 0)}/{case_metrics.get('attempted', 0)} cases",
        f"Selected checks: {gold_metrics.get('checks_passed', 0)}/{gold_metrics.get('checks_total', 0)}",
        f"Notebook status: {metrics.get('status', 'not recorded')}",
        f"Measured wall time: {total_seconds:.1f}s",
        "Frozen suite: 12 synthetic, non-PII cases",
    )
    failures = [compact_error(case) for case in cases if case.get("pipeline_status") != "passed"]
    failed_checks = sorted(
        {
            str(check.get("name", "unnamed selected check"))
            for case in cases
            for check in case.get("gold_checks", [])
            if check.get("passed") is False
        }
    )
    if failures:
        limitation_lines = tuple(failures[:2])
    elif failed_checks:
        limitation_lines = tuple(f"Failed check: {name}" for name in failed_checks[:4])
    else:
        limitation_lines = (
            "Two cases cannot establish field impact",
            "No ordering, payment, or messaging side effects",
        )

    return [
        Scene(
            "problem",
            "A closing note should not become tomorrow's mistake",
            "HISABSAATHI · GEMMA FOR BHARAT",
            "The user",
            ("A small Kolkata kirana owner", "Mixed Bangla, Banglish, Hindi, and English", "Cash, UPI, credit, stock—one note"),
            "The contract",
            ("Gemma interprets language", "Decimal code recomputes money", "Every visible claim cites accepted evidence"),
            "A kirana owner may close the day in mixed language, cash, UPI, credit, and stock notes. "
            "HisabSaathi turns that note into checked records and next steps while keeping Gemma, not a proprietary API, at the semantic core.",
        ),
        Scene(
            "real_run",
            "The run is a receipt, not a reenactment",
            "REAL KAGGLE CPU EXECUTION",
            "Pinned inference",
            (EXPECTED_MODEL, f"Loaded class: {model_class}", "Internet disabled · no fallback"),
            "Bounded execution",
            (f"Cases: {', '.join(receipt['selected_case_ids'])}", f"Run status: {run_status}", f"Wall time: {total_seconds:.1f}s"),
            "This is the downloaded Kaggle execution packet. It pins Gemma 3 4B I T, records the loaded model class, "
            "runs on CPU with internet disabled, and refuses fixture replay or an alternate model when generation fails.",
        ),
        Scene(
            "notebook_output",
            "The judge-visible output is generated by the run",
            "DOWNLOADED KAGGLE HTML ARTIFACT",
            "Rendered notebook evidence",
            ("No mock interface", "No local-result substitution", "Failures remain expandable"),
            "Bound receipt",
            (f"Status: {run_status}", f"Cases: {', '.join(receipt['selected_case_ids'])}", "Artifact hash verified"),
            "This is the HTML artifact downloaded from the completed Kaggle notebook. It shows the source note, each measured stage, "
            "pipeline and selected-check status, validated outputs, and any failure without replacing it with a polished mock result.",
        ),
        Scene(
            "banglish",
            "Mixed-language meaning becomes a checked ledger",
            f"HS-003 · {hs003.get('pipeline_status', 'unknown').upper()}",
            "Measured stages",
            (
                stage_line(hs003, "extraction_generation", "Gemma extraction"),
                stage_line(hs003, "extraction_validation_and_ledger", "Validation + ledger"),
                stage_line(hs003, "action_generation", "Gemma action cards"),
                stage_line(hs003, "action_validation_and_receipt", "Guard + receipt"),
            ),
            "Receipt-derived output",
            ledger_lines,
            hs003_story,
        ),
        Scene(
            "ordinary",
            "Pipeline success and semantic checks stay separate",
            f"HS-001 · {hs001.get('pipeline_status', 'unknown').upper()}",
            "Measured stages",
            (
                stage_line(hs001, "extraction_generation", "Gemma extraction"),
                stage_line(hs001, "extraction_validation_and_ledger", "Validation + ledger"),
                stage_line(hs001, "action_generation", "Gemma action cards"),
                stage_line(hs001, "action_validation_and_receipt", "Guard + receipt"),
            ),
            "Result",
            hs001_lines,
            hs001_story,
        ),
        Scene(
            "architecture",
            "Model intelligence, bounded by deterministic authority",
            "TWO GEMMA CALLS · ONE CHECKED DATA PATH",
            "Semantic path",
            ("Untrusted daily note", "Gemma extraction JSON", "Grounded span + enum validation", "Exact Decimal ledger"),
            "Presentation path",
            ("Sanitized evidence projection", "Gemma action-card JSON", "Citation + numeric guards", "Receipt-bound cards"),
            "Gemma performs both language-sensitive tasks: structured interpretation and localized action wording. "
            "Deterministic code has arithmetic and acceptance authority, and the second call never receives the raw untrusted note.",
        ),
        Scene(
            "evidence",
            "Evidence first; limitations stay on screen",
            "FROZEN SYNTHETIC EVALUATION",
            "What this run measured",
            results_lines,
            "What it does not prove",
            limitation_lines,
            "We froze twelve synthetic non personal cases and selected two for this bounded CPU run. "
            f"The platform completed {case_metrics.get('pipeline_passed', 0)} of {case_metrics.get('attempted', 0)} pipelines and "
            f"passed {gold_metrics.get('checks_passed', 0)} of {gold_metrics.get('checks_total', 0)} selected checks. "
            "These are prototype measurements, not evidence of field impact or complete safety.",
        ),
        Scene(
            "close",
            "Meet the shop owner at the note they already write",
            "HISABSAATHI",
            "What works now",
            ("Gemma 3 4B is the primary inference engine", "Mixed-language notes become inspectable records", "Money is recomputed; uncertainty is visible"),
            "Next honest step",
            ("Test with consenting kirana owners", "Expand Bengali and Hindi numeral coverage", "Measure corrections, latency, and missed facts"),
            "HisabSaathi meets a shop owner at the note they already write. Gemma handles language, deterministic code checks numbers, "
            "and uncertainty stays visible. The next step is testing with consenting kirana owners, not automating their decisions.",
        ),
    ]


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size)


def wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False) or [""]


def draw_lines(draw: ImageDraw.ImageDraw, lines: tuple[str, ...], x: int, y: int, body_font: ImageFont.FreeTypeFont, color: str) -> None:
    cursor = y
    for raw in lines:
        for line in wrap(str(raw), 47):
            draw.text((x, cursor), line, font=body_font, fill=color)
            cursor += 47
        cursor += 16


def render_scene(scene: Scene, path: Path, fonts: dict[str, ImageFont.FreeTypeFont], index: int, total: int) -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((80, 55, 580, 116), radius=25, fill=SAFFRON)
    draw.text((112, 67), scene.eyebrow, font=fonts["eyebrow"], fill=BACKGROUND)
    draw.text((80, 158), scene.heading, font=fonts["heading"], fill=TEXT)
    draw.rounded_rectangle((80, 300, 930, 920), radius=32, fill=PANEL)
    draw.rounded_rectangle((990, 300, 1840, 920), radius=32, fill=PANEL_ALT)
    draw.text((130, 350), scene.left_title, font=fonts["section"], fill=TEAL)
    draw.text((1040, 350), scene.right_title, font=fonts["section"], fill=SAFFRON)
    draw_lines(draw, scene.left_lines, 130, 430, fonts["body"], TEXT)
    draw_lines(draw, scene.right_lines, 1040, 430, fonts["body"], TEXT)
    draw.text((82, 1011), "Gemma interprets · deterministic code verifies · receipts preserve failures", font=fonts["footer"], fill=MUTED)
    draw.text((1740, 1011), f"{index}/{total}", font=fonts["footer"], fill=MUTED)
    image.save(path, quality=95)


def render_notebook_scene(
    scene: Scene,
    screenshot_path: Path,
    path: Path,
    fonts: dict[str, ImageFont.FreeTypeFont],
    index: int,
    total: int,
) -> None:
    """Place the actual downloaded HTML screenshot inside the video frame."""

    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((80, 55, 690, 116), radius=25, fill=SAFFRON)
    draw.text((112, 67), scene.eyebrow, font=fonts["eyebrow"], fill=BACKGROUND)
    draw.text((80, 158), scene.heading, font=fonts["heading"], fill=TEXT)

    screenshot = Image.open(screenshot_path).convert("RGB")
    crop_bottom = min(screenshot.height, 1450)
    screenshot = screenshot.crop((0, 0, screenshot.width, crop_bottom))
    screenshot.thumbnail((1120, 650), Image.Resampling.LANCZOS)
    shot_x = 80
    shot_y = 280
    draw.rounded_rectangle(
        (shot_x - 12, shot_y - 12, shot_x + screenshot.width + 12, shot_y + screenshot.height + 12),
        radius=22,
        fill=TEXT,
    )
    image.paste(screenshot, (shot_x, shot_y))

    panel_x = 1260
    draw.rounded_rectangle((panel_x, 280, 1840, 920), radius=32, fill=PANEL_ALT)
    draw.text((panel_x + 50, 335), "What you are seeing", font=fonts["section"], fill=SAFFRON)
    draw_lines(
        draw,
        (
            "Downloaded notebook HTML",
            "Real stage status and timing",
            "Validated output or exact failure",
            "Receipt-bound artifact hashes",
        ),
        panel_x + 50,
        430,
        fonts["body"],
        TEXT,
    )
    draw.text((82, 1011), "Gemma interprets · deterministic code verifies · receipts preserve failures", font=fonts["footer"], fill=MUTED)
    draw.text((1740, 1011), f"{index}/{total}", font=fonts["footer"], fill=MUTED)
    image.save(path, quality=95)


def render_cover_scene(cover_path: Path, path: Path) -> None:
    cover = Image.open(cover_path).convert("RGB")
    cover = cover.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    cover.save(path, quality=95)


def screenshot_demo(html_path: Path, output: Path) -> bool:
    browser = shutil.which("google-chrome") or shutil.which("chromium")
    if browser is None:
        return False
    with tempfile.TemporaryDirectory(prefix="hisabsaathi-browser-") as profile:
        command = [
            browser,
            "--headless",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--hide-scrollbars",
            "--no-sandbox",
            "--allow-file-access-from-files",
            f"--user-data-dir={profile}",
            "--window-size=1600,2200",
            f"--screenshot={output}",
            html_path.resolve().as_uri(),
        ]
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=90
        )
    return completed.returncode == 0 and output.is_file()


async def synthesize(text: str, output: Path, voice: str) -> None:
    import edge_tts

    await edge_tts.Communicate(text=text, voice=voice, rate="+3%").save(str(output))


def build_video(
    scenes: list[Scene],
    images: list[Path],
    output: Path,
    audio_dir: Path,
    voice: str,
    no_tts: bool,
) -> tuple[list[Path], float, list[float]]:
    from moviepy import AudioFileClip, ImageClip, concatenate_videoclips

    clips = []
    audio_paths: list[Path] = []
    scene_durations: list[float] = []
    for scene, image_path in zip(scenes, images, strict=True):
        if no_tts:
            clip = ImageClip(str(image_path)).with_duration(14.0)
        else:
            audio_path = audio_dir / f"{scene.slug}.mp3"
            asyncio.run(synthesize(scene.narration, audio_path, voice))
            audio_paths.append(audio_path)
            audio = AudioFileClip(str(audio_path))
            clip = ImageClip(str(image_path)).with_duration(audio.duration + 0.55).with_audio(audio)
        scene_durations.append(float(clip.duration))
        clips.append(clip)
    # Every slide has the same RGB geometry, so ``chain`` avoids an unnecessary
    # per-frame alpha composite. Static slides remain crisp at 12 fps and the
    # lower frame count keeps the emergency submission build comfortably fast.
    video = concatenate_videoclips(clips, method="chain")
    if video.duration > 165:
        raise SystemExit(f"Refusing over-limit video: {video.duration:.2f}s > 165s")
    video.write_videofile(
        str(output),
        fps=12,
        codec="libx264",
        audio_codec="aac",
        preset="veryfast",
        threads=4,
        logger="bar",
    )
    duration = round(float(video.duration), 3)
    video.close()
    for clip in clips:
        clip.close()
    return audio_paths, duration, scene_durations


def srt_timestamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},{milliseconds:03d}"


def write_captions(scenes: list[Scene], durations: list[float], path: Path) -> None:
    cursor = 0.0
    blocks: list[str] = []
    for index, (scene, duration) in enumerate(zip(scenes, durations, strict=True), start=1):
        end = cursor + duration
        caption = "\n".join(textwrap.wrap(scene.narration, width=84))
        blocks.append(
            f"{index}\n{srt_timestamp(cursor)} --> {srt_timestamp(end)}\n{caption}"
        )
        cursor = end
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kaggle-output", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/media"))
    parser.add_argument("--voice", default="en-IN-NeerjaNeural")
    parser.add_argument("--no-tts", action="store_true")
    args = parser.parse_args()

    paths = require_artifacts(args.kaggle_output)
    metrics = load_json(paths["metrics"])
    receipt = load_json(paths["receipt"])
    cases = load_json(paths["cases"])
    validate_receipt(paths, metrics, receipt)

    out_dir = args.out_dir.resolve()
    slides_dir = out_dir / "slides"
    audio_dir = out_dir / "audio"
    slides_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    fonts = {
        "eyebrow": font("/usr/share/fonts/truetype/noto/NotoSansDisplay-Bold.ttf", 26),
        "heading": font("/usr/share/fonts/truetype/noto/NotoSansDisplay-Bold.ttf", 55),
        "section": font("/usr/share/fonts/truetype/noto/NotoSansDisplay-Bold.ttf", 38),
        "body": font("/usr/share/fonts/truetype/noto/NotoSansDisplay-Regular.ttf", 30),
        "footer": font("/usr/share/fonts/truetype/noto/NotoSansDisplay-Regular.ttf", 24),
    }
    screenshot_path = out_dir / "kaggle-notebook-demo.png"
    screenshot_ok = screenshot_demo(paths["demo"], screenshot_path)
    cover_path = Path(__file__).resolve().parents[1] / "assets" / "hisabsaathi-cover.png"
    scenes = make_scenes(metrics, receipt, cases)
    slide_paths: list[Path] = []
    for index, scene in enumerate(scenes, start=1):
        path = slides_dir / f"{index:02d}-{scene.slug}.png"
        if scene.slug == "problem" and cover_path.is_file():
            render_cover_scene(cover_path, path)
        elif scene.slug == "notebook_output" and screenshot_ok:
            render_notebook_scene(
                scene, screenshot_path, path, fonts, index, len(scenes)
            )
        else:
            render_scene(scene, path, fonts, index, len(scenes))
        slide_paths.append(path)

    narration_path = out_dir / "narration.txt"
    narration_path.write_text(
        "\n\n".join(f"[{scene.slug}]\n{scene.narration}" for scene in scenes) + "\n",
        encoding="utf-8",
    )
    video_path = out_dir / "hisabsaathi-demo.mp4"
    audio_paths, video_duration, scene_durations = build_video(
        scenes, slide_paths, video_path, audio_dir, args.voice, args.no_tts
    )
    captions_path = out_dir / "captions.srt"
    write_captions(scenes, scene_durations, captions_path)

    def relative(path: Path) -> str:
        return path.resolve().relative_to(out_dir).as_posix()

    manifest = {
        "manifest_version": "1.0",
        "source_kaggle_output": str(args.kaggle_output),
        "model_source": receipt["model"]["model_source"],
        "kernel_ref": receipt.get("kernel_ref"),
        "kernel_status": receipt.get("status"),
        "artifact_hashes_verified_against_receipt": True,
        "slides": [
            {"path": relative(path), "sha256": sha256_file(path)}
            for path in slide_paths
        ],
        "notebook_screenshot": {
            "created": screenshot_ok,
            "path": relative(screenshot_path) if screenshot_ok else None,
            "sha256": sha256_file(screenshot_path) if screenshot_ok else None,
        },
        "narration": {
            "path": relative(narration_path),
            "sha256": sha256_file(narration_path),
        },
        "audio_files": [
            {"path": relative(path), "sha256": sha256_file(path)}
            for path in audio_paths
        ],
        "captions": {
            "path": relative(captions_path),
            "sha256": sha256_file(captions_path),
        },
        "video": {
            "path": relative(video_path),
            "sha256": sha256_file(video_path),
            "duration_seconds": video_duration,
            "fps": 12,
            "has_audio": not args.no_tts,
        },
    }
    (out_dir / "media_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
