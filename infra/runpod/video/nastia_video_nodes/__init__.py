"""Узлы ворклоу полигона видео, которых нет в ядре ComfyUI, — без тяжёлых пакетов-источников.

* FL_RIFE, FL_IntToFloat — файлы ComfyUI_Fill-Nodes (filliptm, Apache-2.0, `fill/LICENSE`)
  кладёт в `fill/` Dockerfile на закреплённом коммите; весь пакет не ставится (десятки
  зависимостей — API-сервисы, агенты, PDF — и свои HTTP-маршруты сервера ComfyUI).
  Веса RIFE запечены в `fill/nodes/cache/rife_models/` (FL_RIFE берёт их оттуда).
* FastFilmGrain — `film_grain.py` (comfyui-vrgamedevgirl, коммит под MIT, см. NOTICE).
* NastiaSVIProCond — `svi.py`: условие SVI 2.0 Pro для длинных роликов кусками (3 дек, опыт E3).

Имена классов — как в исходных пакетах: ворклоу владельца ссылаются на них.
"""

from .film_grain import FastFilmGrain
from .fill.nodes.utility.FL_NumberConverter import FL_IntToFloat
from .fill.nodes.video.FL_RIFE import FL_RIFE
from .svi import NastiaSVIProCond

NODE_CLASS_MAPPINGS = {
    "FL_RIFE": FL_RIFE,
    "FL_IntToFloat": FL_IntToFloat,
    "FastFilmGrain": FastFilmGrain,
    "NastiaSVIProCond": NastiaSVIProCond,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FL_RIFE": "FL RIFE Frame Interpolation",
    "FL_IntToFloat": "FL Int to Float",
    "FastFilmGrain": "Fast Film Grain",
    "NastiaSVIProCond": "Nastia SVI 2.0 Pro conditioning",
}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

# Время по узлам и загрузкам моделей для ответа задачи (2 дек, `timings_hook.py`). Узлы выше
# важнее времени: любой сбой здесь их загрузку не роняет.
try:
    from . import timings_hook

    timings_hook.install()
except Exception:  # noqa: BLE001
    pass
