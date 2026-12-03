"""Сборка образа видео-воркера (4 дек, v2.7): потоки кодировщика mp4 в ComfyUI — из NASTIA_ENCODE_THREADS.

PyAV открывает x264 с потоками «авто» (по числу ядер хоста, до 128) и режет кадр на куски — кадр ждёт самый медленный
кусок. На занятом хосте serverless (5090, 120 ядер) запись ролика 5 с шла 38–41 с вместо 4–8. nastia_start.sh ставит
NASTIA_ENCODE_THREADS = потолок потоков процессора; пусто или 0 — как в стоке («авто»).

Строка вставляется сразу после создания видеопотока в `VideoFromComponents.save_to` (путь CreateVideo → SaveVideo
нашего ворклоу). Место не нашлось (другая версия ComfyUI) — сборка падает, а не молча собирает образ без правки.
  python patch_encode_threads.py [/comfyui]
"""
import sys
from pathlib import Path

MARK = "# nastia v2.7: потоки кодировщика"
ANCHOR = "            video_stream = output.add_stream(VIDEO_ENCODERS[output_codec], rate=frame_rate)\n"
LINE = ('            video_stream.codec_context.thread_count = int(os.environ.get("NASTIA_ENCODE_THREADS") or 0)  '
        + MARK + "\n")


def patch(comfy_dir: Path) -> None:
    path = comfy_dir / "comfy_api" / "latest" / "_input_impl" / "video_types.py"
    src = path.read_text(encoding="utf-8")
    if MARK in src:
        print("video_types.py: потоки кодировщика уже из NASTIA_ENCODE_THREADS")
        return
    if src.count(ANCHOR) != 1 or "\nimport os\n" not in src:
        sys.exit("video_types.py: не нашлось места для потоков кодировщика (другая версия ComfyUI?) — сборка стоп")
    path.write_text(src.replace(ANCHOR, ANCHOR + LINE), encoding="utf-8")
    print("video_types.py: потоки кодировщика — из NASTIA_ENCODE_THREADS")


if __name__ == "__main__":
    patch(Path(sys.argv[1] if len(sys.argv) > 1 else "/comfyui"))
