from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.util import Inches, Pt


ROOT = Path("/home/rsnb/Desktop/Minor_project/ciclops/Code_base")
PPTX_PATH = ROOT / "Development of Open source laser triangulation 3d scanning platform.pptx"
BACKUP_PATH = ROOT / "Development of Open source laser triangulation 3d scanning platform.backup.pptx"
TMP_DIR = ROOT / "tools" / ".ppt_tmp"


def ensure_backup() -> None:
    if not BACKUP_PATH.exists():
        BACKUP_PATH.write_bytes(PPTX_PATH.read_bytes())


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/TTF/arial.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ]
    if bold:
        candidates = [
            "/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        ] + candidates
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def build_calibration_montage() -> Path:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TMP_DIR / "calibration_samples_montage.png"

    files = [
        (
            ROOT
            / "Desktop_Laser_scanner/LaserScannerDatasets/Calibration_Dataset/CAL1/raw_images/camera/pose_0000_off.png",
            "Raw camera image",
        ),
        (
            ROOT
            / "Desktop_Laser_scanner/LaserScannerDatasets/Calibration_Dataset/CAL1/output/annotated/camera/pose_0000_off_annotated.png",
            "Checkerboard detected",
        ),
        (
            ROOT
            / "Desktop_Laser_scanner/LaserScannerDatasets/Calibration_Dataset/CAL1/raw_images/laser/pose_0000_on.png",
            "Raw laser image",
        ),
        (
            ROOT
            / "Desktop_Laser_scanner/LaserScannerDatasets/Calibration_Dataset/CAL1/output/annotated/laser/pose_0000_on_annotated.png",
            "Laser line identified",
        ),
    ]

    tile_w = 720
    tile_h = 405
    header_h = 54
    gap = 26
    padding = 28

    canvas_w = padding * 2 + tile_w * 2 + gap
    canvas_h = padding * 2 + (header_h + tile_h) * 2 + gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(28, bold=True)
    label_font = load_font(24, bold=False)

    for i, (img_path, label) in enumerate(files):
        row = i // 2
        col = i % 2
        x = padding + col * (tile_w + gap)
        y = padding + row * (header_h + tile_h + gap)

        draw.rounded_rectangle(
            (x, y, x + tile_w, y + header_h + tile_h),
            radius=14,
            fill="white",
            outline="#333333",
            width=3,
        )
        draw.rectangle((x, y, x + tile_w, y + header_h), fill="#f2f2f2")
        draw.text((x + 18, y + 11), label, fill="black", font=label_font)

        img = Image.open(img_path).convert("RGB")
        # Contain the image inside the tile while preserving the original content.
        img.thumbnail((tile_w - 10, tile_h - 10), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (tile_w, tile_h), "white")
        ix = (tile_w - img.width) // 2
        iy = (tile_h - img.height) // 2
        tile.paste(img, (ix, iy))
        canvas.paste(tile, (x, y + header_h))

    draw.text((padding, 8), "Calibration image samples", fill="black", font=title_font)
    canvas.save(out_path)
    return out_path


def clone_slide(prs: Presentation, source_index: int):
    source = prs.slides[source_index]
    blank = prs.slide_layouts[10]
    dest = prs.slides.add_slide(blank)
    for shape in source.shapes:
        dest.shapes._spTree.insert_element_before(deepcopy(shape.element), "p:extLst")
    return dest


def format_text_frame(text_frame, lines: list[str], size_pt: int = 28) -> None:
    text_frame.clear()
    for idx, line in enumerate(lines):
        p = text_frame.paragraphs[0] if idx == 0 else text_frame.add_paragraph()
        p.text = line
        p.level = 0
        if p.runs:
            run = p.runs[0]
            run.font.name = "Arial"
            run.font.size = Pt(size_pt)


def set_title(shape, text: str) -> None:
    tf = shape.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.text = text
    if p.runs:
        run = p.runs[0]
        run.font.name = "Arial"
        run.font.size = Pt(40)
        run.font.bold = True


def make_text_slide(prs: Presentation, source_index: int, title: str, lines: list[str]):
    slide = clone_slide(prs, source_index)
    title_shape = slide.shapes[0]
    body_shape = slide.shapes[1]
    set_title(title_shape, title)
    format_text_frame(body_shape.text_frame, lines, size_pt=28)
    return slide


def make_image_slide(prs: Presentation, source_index: int, title: str, image_path: Path):
    slide = clone_slide(prs, source_index)
    title_shape = slide.shapes[0]
    body_shape = slide.shapes[1]
    set_title(title_shape, title)
    body_shape._element.getparent().remove(body_shape._element)

    slide.shapes.add_picture(str(image_path), Inches(1.03), Inches(1.08), width=Inches(7.95))
    caption = slide.shapes.add_textbox(Inches(3.15), Inches(4.97), Inches(3.9), Inches(0.35))
    format_text_frame(caption.text_frame, ["Fig : Calibration image samples"], size_pt=20)
    return slide


def reorder_new_slides(prs: Presentation, insert_positions: list[int]) -> None:
    sld_id_lst = prs.slides._sldIdLst
    new_slide_elements = list(sld_id_lst)[-len(insert_positions) :]
    for el in new_slide_elements:
        sld_id_lst.remove(el)
    for insert_at, el in zip(insert_positions, new_slide_elements):
        sld_id_lst.insert(insert_at, el)


def main() -> None:
    ensure_backup()
    montage_path = build_calibration_montage()
    prs = Presentation(str(BACKUP_PATH))

    remote_camera = make_text_slide(
        prs,
        source_index=9,
        title="Methodology[5]: Remote Camera",
        lines=[
            "Smartphone camera linked to desktop through local Wi-Fi connection",
            "Live preview and shutter commands issued from desktop interface",
            "Captured frames transferred through local HTTP service",
            "Fixed optics profile reused across calibration and scan session",
        ],
    )
    calibration = make_text_slide(
        prs,
        source_index=9,
        title="Methodology[6]: Calibration",
        lines=[
            "First reference frame defines fixed camera optics for the full session",
            "Camera calibration estimates intrinsic matrix and lens distortion",
            "Laser calibration fits the laser plane from stripe on checkerboard",
            "Axis calibration estimates turntable center and rotation direction",
            "Unified calibration bundle is used during 3D reconstruction",
        ],
    )
    calibration_images = make_image_slide(
        prs,
        source_index=9,
        title="Methodology[7]: Calibration Image Samples",
        image_path=montage_path,
    )
    stripe_detection = make_text_slide(
        prs,
        source_index=9,
        title="Methodology[8]: Laser Stripe Detection",
        lines=[
            "Acquire paired laser OFF and laser ON images at each pose",
            "Build intensity-difference ROI to isolate laser candidates",
            "Apply sub-pixel stripe extraction only inside the ROI",
            "Reject glare and noise using color and geometric constraints",
            "Use extracted centerline for laser plane fitting and triangulation",
        ],
    )
    point_cloud = make_text_slide(
        prs,
        source_index=9,
        title="Methodology[9]: Point Cloud Extraction",
        lines=[
            "Convert stripe pixels to 3D points using camera matrix and laser plane",
            "Rotate each laser profile into common turntable coordinates",
            "Merge profiles and filter outliers to obtain dense point cloud",
            "Export .ply or .xyz for MeshLab, CloudCompare, Blender and Fusion 360",
        ],
    )

    # Insert after slide 8, after slide 9, after calibration, after samples, and after slide 10.
    reorder_new_slides(prs, insert_positions=[8, 10, 11, 12, 14])
    prs.save(str(PPTX_PATH))


if __name__ == "__main__":
    main()
