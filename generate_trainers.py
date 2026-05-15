#!/usr/bin/env python3
"""
Lesson6-LP 用日本人トレーナー画像生成スクリプト
Vertex AI (gemini-3-pro-image-preview) を使用して3枚の日本人人物画像を生成する
"""

import io
import os
from pathlib import Path

from google import genai
from google.genai import types
from PIL import Image

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "study-ai-496104")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
MODEL = "gemini-3-pro-image-preview"
OUTPUT_DIR = Path(__file__).parent / "images"

TRAINERS = [
    {
        "filename": "trainer1_sato.jpg",
        "prompt": (
            "Professional portrait photo of a Japanese male personal trainer in his late 30s. "
            "Athletic muscular build, short black hair, confident and friendly expression. "
            "Wearing a fitted dark athletic shirt. "
            "Standing in a modern luxury gym with dark background and subtle lighting. "
            "Studio-quality portrait, sharp focus, cinematic lighting, high-end fitness photography. "
            "4:5 portrait aspect ratio. Photorealistic."
        ),
    },
    {
        "filename": "trainer2_takahashi.jpg",
        "prompt": (
            "Professional portrait photo of a Japanese female nutrition specialist and personal trainer in her early 40s. "
            "Slim athletic build, shoulder-length black hair, warm and professional smile. "
            "Wearing a stylish dark athletic top. "
            "Standing in a modern luxury private gym with dark background. "
            "Studio-quality portrait, sharp focus, cinematic lighting, high-end fitness photography. "
            "4:5 portrait aspect ratio. Photorealistic."
        ),
    },
    {
        "filename": "trainer3_ito.jpg",
        "prompt": (
            "Professional portrait photo of a Japanese male medical trainer and physical therapist in his mid 40s. "
            "Lean athletic build, neat short black hair, calm and trustworthy expression. "
            "Wearing a dark fitted athletic wear. "
            "Standing in a modern luxury private gym with dark moody background. "
            "Studio-quality portrait, sharp focus, cinematic lighting, high-end fitness photography. "
            "4:5 portrait aspect ratio. Photorealistic."
        ),
    },
]


def generate_image(client: genai.Client, prompt: str, output_path: Path) -> bool:
    print(f"\n生成中: {output_path.name}")
    print(f"プロンプト: {prompt[:80]}...")
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"],
            ),
        )
        for candidate in response.candidates:
            for part in candidate.content.parts:
                if part.inline_data is not None:
                    image = Image.open(io.BytesIO(part.inline_data.data))
                    image.save(output_path, "JPEG", quality=90)
                    print(f"✅ 保存完了: {output_path} ({image.size[0]}x{image.size[1]}px)")
                    return True
        print(f"⚠️  画像データが含まれていませんでした")
        return False
    except Exception as e:
        print(f"❌ エラー: {e}")
        return False


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    client = genai.Client(vertexai=True, project=PROJECT, location=LOCATION)
    print(f"Vertex AI プロジェクト: {PROJECT} / {LOCATION}")
    print(f"モデル: {MODEL}")
    print(f"出力先: {OUTPUT_DIR}")

    results = []
    for trainer in TRAINERS:
        output_path = OUTPUT_DIR / trainer["filename"]
        success = generate_image(client, trainer["prompt"], output_path)
        results.append((trainer["filename"], success))

    print("\n--- 生成結果 ---")
    for filename, success in results:
        status = "✅" if success else "❌"
        print(f"  {status} {filename}")


if __name__ == "__main__":
    main()
