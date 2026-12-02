"""Время по узлам для ответа задачи видео (этап 1 «видео на боевой», 2 дек).

ComfyUI v0.43.0 шлёт `executing` {node: id} перед каждым узлом (execution.py — всегда через
`PromptServer.instance.send_sync`) и {node: None} в конце графа; модели грузит в карту
`comfy.model_management.load_models_gpu` (во всех путях — через атрибут модуля). Обёртки обоих
пишут строки в NASTIA_TIMINGS_FILE (`timings.record`, формат фото); обработчик (другой процесс)
обнуляет файл в начале задачи и кладёт строки в ответ `nastia_timings`.

Граф не меняется. В строках — только номера узлов, классы моделей, события и секунды: без имён
файлов и текста (ворклоу и LoRA — содержимое владельца). Сбой записи генерацию не роняет;
события уходят дальше как были (экран полигона и стоковый обработчик их ждут).
"""

from __future__ import annotations

import time

from . import timings

# События выполнения, которые полезны для разбивки (конец графа, кэш узлов на тёплой машине).
_EVENTS = ("execution_start", "execution_cached", "execution_success", "execution_error", "execution_interrupted")

_installed = False


def _note_event(event, data) -> None:
    try:
        if event == "executing" and isinstance(data, dict):
            timings.record("node", node=data.get("node"), t=round(time.time(), 3))
        elif event in _EVENTS:
            fields = {"event": event, "t": round(time.time(), 3)}
            if event == "execution_cached" and isinstance(data, dict):
                fields["nodes"] = len(data.get("nodes") or [])
            timings.record("event", **fields)
    except Exception:  # noqa: BLE001 — время не важнее ролика
        pass


def _model_names(models) -> list[str]:
    try:
        return sorted({type(getattr(model, "model", model)).__name__ for model in (models or [])})
    except Exception:  # noqa: BLE001
        return []


def install(server_module=None, mm_module=None) -> bool:
    """Поставить обёртки один раз. Нет ComfyUI (сборка образа, тест) — False, без ошибки."""
    global _installed
    if _installed:
        return True
    try:
        if server_module is None:
            import server as server_module  # noqa: PLC0415 — модуль ComfyUI
        if mm_module is None:
            import comfy.model_management as mm_module  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return False
    instance = getattr(getattr(server_module, "PromptServer", None), "instance", None)
    load = getattr(mm_module, "load_models_gpu", None)
    if instance is None or load is None or not hasattr(instance, "send_sync"):
        return False
    send = instance.send_sync

    def send_sync(event, data, sid=None):
        _note_event(event, data)
        return send(event, data, sid)

    def load_models_gpu(models, *args, **kwargs):
        started = time.monotonic()
        try:
            return load(models, *args, **kwargs)
        finally:
            try:
                timings.record("load", models=_model_names(models), s=round(time.monotonic() - started, 3),
                               t=round(time.time(), 3))
            except Exception:  # noqa: BLE001
                pass

    instance.send_sync = send_sync
    mm_module.load_models_gpu = load_models_gpu
    _installed = True
    return True
