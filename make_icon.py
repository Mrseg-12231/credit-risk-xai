"""Tạo icon CreditXAI đa kích thước (assets/creditxai.ico) theo biểu tượng chiếc khiên + dấu tick."""

from pathlib import Path
from PIL import Image, ImageDraw


def make_icon(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Nền bo góc xanh đêm FinTech
    margin = 24
    draw.rounded_rectangle(
        [margin, margin, size - margin, size - margin],
        radius=108,
        fill=(15, 23, 42, 255),
        outline=(29, 78, 216, 255),
        width=18,
    )

    # Vòng sáng nhẹ góc trên bên trong
    draw.rounded_rectangle(
        [margin + 22, margin + 22, size - margin - 22, size - margin - 22],
        radius=88,
        outline=(51, 65, 85, 180),
        width=4,
    )

    # Hình khiên
    shield = [
        (256, 102),
        (382, 150),
        (366, 286),
        (256, 408),
        (146, 286),
        (130, 150),
    ]
    draw.polygon(shield, fill=(29, 78, 216, 255), outline=(147, 197, 253, 255))
    draw.line(shield + [shield[0]], fill=(147, 197, 253, 255), width=14, joint="curve")

    # Dấu tick xanh ngọc bảo
    check = [(198, 256), (242, 300), (326, 206)]
    draw.line(check, fill=(52, 211, 153, 255), width=30, joint="curve")

    sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
    img.save(output_path, format="ICO", sizes=sizes)
    print(f"Saved icon: {output_path}")


if __name__ == "__main__":
    make_icon(Path(__file__).resolve().parent / "assets" / "creditxai.ico")
