"""Обработчик видео-воркера (9 ноя): стоковый worker-comfyui 5.10.0 + ролик в наше
ведро по подписанным ссылкам.

Зачем. RunPod не отдаёт результат работы больше ~20 МБ, а стоковый обработчик без
`BUCKET_ENDPOINT_URL` кладёт ролик base64 прямо в ответ — ролик ~8 с и длиннее до
бэкенда не доходил. Стоковая выгрузка в S3 (`rp_upload`) требует ключи от ведра на
воркере — а в нашем ведре данные людей. Поэтому ключей на воркере нет: бэкенд кладёт
в задачу `input.nastia_upload.targets` — подписанные ссылки на ЗАПИСЬ (PUT) отдельных
ключей `playground-video/u-<метка>-<n>.<ext>` с типом в подписи; каждая пишет ровно
свой файл и живёт чуть дольше жизни работы.

Как. Стоковый `handler.py` переименован в образе в `comfy_stock_handler.py` и
импортируется как модуль; его файлы проходят через `rp_upload.upload_image(job_id,
путь)`, когда задан `BUCKET_ENDPOINT_URL`. На время задачи со ссылками мы ставим
этот флаг и подменяем `rp_upload` своим загрузчиком:
* файл видео со свободной ссылкой своего типа → PUT по ссылке; в ответе
  `{"type": "s3_key", "data": <ключ>}` (ссылки в ответ не идут);
* ссылки нет (кадр PNG, тип без слота) → как раньше, base64 в ответе;
* PUT не удался после повторов → ошибка файла в `errors` (стоковое поведение).
Задача без ссылок (старый бэкенд, фото) — стоковый путь без изменений.

Воркер берёт одну задачу за раз (concurrency 1 у serverless по умолчанию), поэтому
состояние задачи — в модуле.

❗️Ссылки и имена файлов — не в журнал (имя файла несёт префикс из ворклоу
владельца): печатаем только тип, размер и номер.

Время и паспорт (2 дек, этап 1 «видео на боевой»; как у фото-воркера). Пакет узлов
(`nastia_video_nodes/timings_hook.py`) пишет в NASTIA_TIMINGS_FILE начало каждого узла,
загрузки моделей в карту и события выполнения; обработчик обнуляет файл в начале задачи и
кладёт строки в ответ `nastia_timings` + свои: секунды каждого узла с классом из графа задачи
(`node_s`) и отправку ролика (`put`). `nastia_worker` — паспорт машины (карта, номер задачи
процесса, репо моделей); задача №1 процесса ещё ждёт ComfyUI своим опросом и отдаёт фазы
запуска `boot` (метки nastia_start.sh и прогрева RTX — секунды от старта контейнера). Только
числа, номера узлов и классы — без текста узлов и имён файлов.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import time
from functools import lru_cache
from typing import Any

import comfy_stock_handler as stock
import requests

KEY_MARK = "nastia-key:"
B64_MARK = "nastia-b64:"
PUT_ATTEMPTS = 3
PUT_PAUSES = (2.0, 6.0)
PUT_TIMEOUT = (15, 900)  # соединение, чтение ответа (большой ролик на медленной линии)
TIMINGS_FILE = os.environ.get("NASTIA_TIMINGS_FILE", "/tmp/nastia_timings.jsonl")
BOOT_FILE = os.environ.get("NASTIA_BOOT_FILE", "/tmp/nastia_boot.txt")
COMFY_HOST = os.environ.get("COMFY_HOST", "127.0.0.1:8188")
COMFY_READY_WAIT_S = 180.0
HANDLER_IMPORTED_AT = time.time()
# Метки nastia_start.sh (как у фото) + прогрев RTX (rtx_warmup.py).
BOOT_KEYS = ("start_sh", "comfy_launch", "handler_launch", "gpu_check_ok", "gpu_check_fail", "prefetch_done",
             "rtx_warm", "rtx_warm_fail")
# Конец узла — начало следующего или событие конца графа.
END_EVENTS = ("execution_success", "execution_error", "execution_interrupted")

_targets: list[dict[str, str]] = []
_events: list[dict[str, Any]] = []
_jobs = 0
_boot: dict[str, Any] = {}
_cpu_at_start: tuple[float, dict[str, float]] = (0.0, {})


def _clean_targets(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, dict):
        return []
    found = []
    for target in raw.get("targets") or []:
        if not isinstance(target, dict):
            continue
        ext, content_type, key, url = (str(target.get(k) or "") for k in ("ext", "content_type", "key", "url"))
        if ext and content_type and key.startswith("playground-video/") and url.startswith("https://"):
            found.append({"ext": ext.lower(), "content_type": content_type, "key": key, "url": url})
    return found


def _take(ext: str) -> dict[str, str] | None:
    for index, target in enumerate(_targets):
        if target["ext"] == ext:
            return _targets.pop(index)
    return None


def _put(path: str, target: dict[str, str]) -> None:
    size = os.path.getsize(path)
    last: Exception | None = None
    started = time.monotonic()
    for attempt in range(PUT_ATTEMPTS):
        try:
            with open(path, "rb") as body:
                answer = requests.put(
                    target["url"],
                    data=body,
                    headers={"Content-Type": target["content_type"], "Content-Length": str(size)},
                    timeout=PUT_TIMEOUT,
                )
            if answer.status_code in (200, 201, 204):
                print(f"nastia-upload - {target['ext']} {size} Б положен (попытка {attempt + 1})")
                _events.append({"kind": "put", "ext": target["ext"], "s": round(time.monotonic() - started, 3),
                                "bytes": size, "attempts": attempt + 1})
                return
            last = RuntimeError(f"хранилище ответило {answer.status_code}")
            if answer.status_code < 500 and answer.status_code != 429:
                break  # 403 (истекла/не та подпись) повтором не лечится
        except requests.RequestException as error:
            last = RuntimeError(f"сеть: {type(error).__name__}")
        if attempt < PUT_ATTEMPTS - 1:
            time.sleep(PUT_PAUSES[min(attempt, len(PUT_PAUSES) - 1)])
    raise RuntimeError(f"ролик {target['ext']} {size} Б не положен в хранилище: {last}")


class _Uploader:
    """Подмена `runpod.serverless.utils.rp_upload` для стокового обработчика."""

    @staticmethod
    def upload_image(job_id: str, path: str) -> str:  # noqa: ARG004 — подпись стокового вызова
        ext = os.path.splitext(path)[1].lstrip(".").lower()
        target = _take(ext)
        if target is None:
            with open(path, "rb") as file:
                return B64_MARK + base64.b64encode(file.read()).decode("ascii")
        _put(path, target)
        return KEY_MARK + target["key"]


def _relabel(result: Any) -> Any:
    if not isinstance(result, dict):
        return result
    for item in result.get("images") or []:
        if not isinstance(item, dict) or not isinstance(item.get("data"), str):
            continue
        data = item["data"]
        if data.startswith(KEY_MARK):
            item["type"], item["data"] = "s3_key", data[len(KEY_MARK) :]
        elif data.startswith(B64_MARK):
            item["type"], item["data"] = "base64", data[len(B64_MARK) :]
    return result


@lru_cache(maxsize=1)
def _gpu_name() -> str:
    """Имя карты по `nvidia-smi` — один раз на процесс; кусок MIG — с профилем (как у фото)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    lines = out.stdout.strip().splitlines() if out.returncode == 0 else []
    if not lines:
        return "unknown"
    profile = _mig_profile()
    return f"{lines[0].strip()} MIG {profile}" if profile else lines[0].strip()


def _mig_profile() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"\bMIG\s+(\d+g\.\d+gb)\b", out.stdout or "") if out.returncode == 0 else None
    return found.group(1) if found else None


def _wait_comfy() -> float | None:
    """Ждать, пока ComfyUI ответит (задача №1 после холодного старта); время готовности или None."""
    deadline = time.monotonic() + COMFY_READY_WAIT_S
    url = f"http://{COMFY_HOST}/"
    while time.monotonic() < deadline:
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return time.time()
        except requests.RequestException:
            pass
        time.sleep(0.05)
    return None


def _read_boot() -> dict[str, str]:
    found: dict[str, str] = {}
    try:
        with open(BOOT_FILE, encoding="utf-8") as file:
            for line in file:
                key, sep, value = line.strip().partition("=")
                if sep and key:
                    found[key] = value
    except OSError:
        pass
    return found


def _num(value: Any) -> float | None:
    try:
        return float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        return None


def _boot_passport(job_start: float, comfy_ready: float | None, job_done: float) -> dict[str, Any]:
    """Фазы запуска в секундах от старта контейнера (t0; нет — от старта скрипта)."""
    raw = _read_boot()
    base = _num(raw.get("t0")) or _num(raw.get("start_sh")) or HANDLER_IMPORTED_AT
    stamps = {key: _num(value) for key, value in raw.items() if key in BOOT_KEYS}
    stamps.update({"handler_import": HANDLER_IMPORTED_AT, "job1_start": job_start,
                   "comfy_ready": comfy_ready, "job1_done": job_done})
    boot: dict[str, Any] = {key: round(value - base, 2) for key, value in stamps.items() if value is not None}
    for key in ("prefetch_files", "prefetch_bytes"):
        value = _num(raw.get(key))
        if value is not None:
            boot[key] = int(value)
    if raw.get("prefetch") and _num(raw.get("prefetch")) is None:
        boot["prefetch"] = raw["prefetch"]  # skip_memory / skip_empty
    # Квота процессора и ограничение потоков (nastia_start.sh, 3 дек): «N/ядер» или «max/ядер» — текстом.
    for key in ("cpu", "cpu_limit"):
        value = (raw.get(key) or "").strip()
        if re.fullmatch(r"(?:\d{1,4}|max)/\d{1,4}", value):
            boot[key] = value
    return boot


def _ram() -> dict[str, int | None]:
    """ОЗУ контейнера, МБ (3 дек, опыты E3b/E3c: ролики 15 с падали от предела ОЗУ контейнера, а не карты).
    Сначала — ComfyUI v0.43 `/system_stats` (`ram_total` / `ram_free`: сам находит cgroup v1/v2 по /proc/self/cgroup;
    на машинах serverless корневые файлы cgroup v2 не читаются); не ответил — файлы cgroup v2 (`memory.max`).
    `ram_anon_mb` — «живая» память (`anon` из memory.stat cgroup v2), где читается. Нет — None."""
    out: dict[str, int | None] = {"ram_limit_mb": None, "ram_free_mb": None, "ram_anon_mb": None}
    try:
        reply = requests.get(os.environ.get("NASTIA_COMFY_STATS", "http://127.0.0.1:8188/system_stats"), timeout=3)
        system = reply.json().get("system") or {}
        for key, name in (("ram_total", "ram_limit_mb"), ("ram_free", "ram_free_mb")):
            value = system.get(key)
            if isinstance(value, int | float) and not isinstance(value, bool) and value >= 0:
                out[name] = int(value) // (1 << 20)
    except Exception:  # noqa: BLE001 — паспорт не роняет ответ задачи
        pass
    base = os.environ.get("NASTIA_CGROUP_DIR", "/sys/fs/cgroup")
    if out["ram_limit_mb"] is None:
        try:
            with open(os.path.join(base, "memory.max"), encoding="utf-8") as file:
                raw = file.read().strip()
            out["ram_limit_mb"] = int(raw) // (1 << 20) if raw.isdigit() else None
        except OSError:
            pass
    try:
        with open(os.path.join(base, "memory.stat"), encoding="utf-8") as file:
            for line in file:
                key, _, value = line.partition(" ")
                if key == "anon" and value.strip().isdigit():
                    out["ram_anon_mb"] = int(value) // (1 << 20)
                    break
    except OSError:
        pass
    return out


def _cpu_counters() -> dict[str, float]:
    """Счётчики процессора своей группы cgroup v2 (4 дек, v2.7; группу находит nastia_start.sh → NASTIA_CGROUP_DIR):
    cpu.stat — работа и торможение квотой (мкс, отрезки), cpu.pressure — сколько процесс ЖДАЛ процессор (PSI `some`
    и `full`, total, мкс). Хост 5090 serverless писал mp4 в 5–7 раз дольше обычного — так видно, квота это или соседи."""
    base = os.environ.get("NASTIA_CGROUP_DIR", "/sys/fs/cgroup")
    found: dict[str, float] = {}
    try:
        with open(os.path.join(base, "cpu.stat"), encoding="utf-8") as file:
            for line in file:
                key, _, value = line.partition(" ")
                if key in ("usage_usec", "throttled_usec", "nr_periods", "nr_throttled") and value.strip().isdigit():
                    found[key] = float(value)
    except OSError:
        pass
    try:
        with open(os.path.join(base, "cpu.pressure"), encoding="utf-8") as file:
            for line in file:
                kind, _, rest = line.partition(" ")
                total = re.search(r"\btotal=(\d+)", rest)
                if kind in ("some", "full") and total:
                    found[f"psi_{kind}_usec"] = float(total.group(1))
    except OSError:
        pass
    return found


def _cpu_job() -> dict[str, float | int]:
    """Процессор за эту задачу: работа (`used_s`), торможение квотой (`throttled_s`, `throttled_pct` отрезков),
    ожидание процессора (`wait_s` — PSI some, `stall_s` — full), длительность (`wall_s`), нагрузка хоста за минуту
    (`load1`) и ядра. Только числа; нечего читать — только длительность, нагрузка и ядра."""
    started, before = _cpu_at_start
    after = _cpu_counters()
    delta = {key: after[key] - before[key] for key in after if key in before and after[key] >= before[key]}
    out: dict[str, float | int] = {}
    for key, name in (("usage_usec", "used_s"), ("throttled_usec", "throttled_s"), ("psi_some_usec", "wait_s"),
                      ("psi_full_usec", "stall_s")):
        if key in delta:
            out[name] = round(delta[key] / 1e6, 1)
    if delta.get("nr_periods"):
        out["throttled_pct"] = round(100 * delta.get("nr_throttled", 0.0) / delta["nr_periods"])
    if started:
        out["wall_s"] = round(time.time() - started, 1)
    try:
        out["load1"] = round(os.getloadavg()[0], 1)
    except OSError:
        pass
    out["cores"] = os.cpu_count() or 0
    return out


def _passport() -> dict[str, Any]:
    return {
        "gpu": _gpu_name(),
        "jobs": _jobs,
        "models_repo": os.environ.get("NASTIA_MODELS_REPO", ""),
        "comfy_args": os.environ.get("NASTIA_COMFY_ARGS", ""),
        **_ram(),
        "cpu_job": _cpu_job(),
        # копия: `_boot` обнуляется в начале следующей задачи, ответ этой задачи не должен пустеть
        **({"boot": dict(_boot)} if _boot else {}),
    }


def _node_classes(job: dict) -> dict[str, str]:
    """Номер узла → класс из графа задачи (до стокового обработчика; текст узлов не берём)."""
    job_input = job.get("input")
    workflow = job_input.get("workflow") if isinstance(job_input, dict) else None
    if not isinstance(workflow, dict):
        return {}
    return {str(node): str(body.get("class_type") or "?") for node, body in workflow.items() if isinstance(body, dict)}


def _node_seconds(rows: list[dict[str, Any]], classes: dict[str, str]) -> list[dict[str, Any]]:
    """Секунды каждого узла: от его начала до начала следующего или конца графа."""
    marks = sorted(
        (row for row in rows
         if isinstance(row.get("t"), int | float)
         and (row.get("kind") == "node" or (row.get("kind") == "event" and row.get("event") in END_EVENTS))),
        key=lambda row: row["t"],
    )
    found = []
    for current, following in zip(marks, marks[1:], strict=False):
        node = current.get("node") if current.get("kind") == "node" else None
        if node is None:
            continue
        found.append({"kind": "node_s", "node": str(node), "class": classes.get(str(node), "?"),
                      "s": round(following["t"] - current["t"], 3)})
    return found


def _reset_timings() -> None:
    try:
        os.remove(TIMINGS_FILE)
    except OSError:
        pass


def _attach_timings(result: Any, classes: dict[str, str]) -> Any:
    rows: list[dict[str, Any]] = []
    try:
        with open(TIMINGS_FILE, encoding="utf-8") as file:
            for line in file:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        pass
    # Сырые отметки начала узлов (`node`) в ответ не идут — только посчитанные секунды (`node_s`):
    # бэкенд хранит не больше 64 строк (`gpu_budget.TIMINGS_MAX`), а у графа видео ~30 узлов.
    seconds = _node_seconds(rows, classes)
    rows = [row for row in rows if row.get("kind") != "node"] + seconds
    rows.extend(_events)
    if isinstance(result, dict):
        if rows:
            result["nastia_timings"] = rows
        result["nastia_worker"] = _passport()
    return result


def _run_stock(job: dict) -> Any:
    """Стоковый обработчик; задача №1 процесса ещё и снимает фазы запуска (паспорт `boot`)."""
    if _jobs != 1:
        return stock.handler(job)
    started = time.time()
    ready = _wait_comfy()
    result = stock.handler(job)
    _boot.update(_boot_passport(started, ready, time.time()))
    return result


def handler(job: dict) -> Any:
    global _targets, _jobs, _cpu_at_start
    _jobs += 1
    _events.clear()
    _boot.clear()
    _reset_timings()
    _cpu_at_start = (time.time(), _cpu_counters())
    classes = _node_classes(job)
    job_input = job.get("input")
    raw = job_input.pop("nastia_upload", None) if isinstance(job_input, dict) else None
    _targets = _clean_targets(raw)
    if not _targets:
        return _attach_timings(_run_stock(job), classes)
    saved_bucket = os.environ.get("BUCKET_ENDPOINT_URL")
    saved_upload = stock.rp_upload
    os.environ["BUCKET_ENDPOINT_URL"] = "nastia-presigned"
    stock.rp_upload = _Uploader
    print(f"nastia-upload - ссылок на запись: {len(_targets)}")
    try:
        return _attach_timings(_relabel(_run_stock(job)), classes)
    finally:
        stock.rp_upload = saved_upload
        if saved_bucket is None:
            os.environ.pop("BUCKET_ENDPOINT_URL", None)
        else:
            os.environ["BUCKET_ENDPOINT_URL"] = saved_bucket
        _targets = []


if __name__ == "__main__":
    import runpod

    print("nastia-upload - обработчик со ссылками на запись")
    runpod.serverless.start({"handler": handler})
