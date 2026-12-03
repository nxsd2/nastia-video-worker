#!/bin/bash
# Быстрый старт фото-воркера (1 дек, «оплата RunPod за НЕ-генерацию»): вместо стокового
# /start.sh worker-comfyui 5.10.0. RunPod оплачивает запуск воркера от старта контейнера
# до готовности обработчика, а первая задача ещё ждёт ComfyUI и грузит модели в карту.
#
# Отличия от стока (поведение то же):
# * проверка карты (torch: CUDA + настоящее ядро — ловит «нет ядер под эту карту») идёт
#   ПАРАЛЛЕЛЬНО со стартом ComfyUI, а не перед ним; провал → гасим ComfyUI и обработчик и
#   выходим с кодом 1, как сток (RunPod пометит воркер нездоровым). Сигнал самому себе не
#   годится: в контейнере скрипт — процесс №1, ему ядро не доставляет SIGTERM без ловушки;
# * `comfy-manager-set-mode offline` — при сборке образа (Dockerfile), не на каждом старте;
# * NASTIA_PREFETCH=1 — файлы моделей (diffusion_models, checkpoints, text_encoders, vae;
#   не LoRA) читаются в память машины параллельно со стартом ComfyUI: при промахе FlashBoot
#   загрузка в карту идёт из памяти, а не с диска. Только если памяти хватает (свободно —
#   меньшее из MemAvailable и лимита контейнера — не меньше размера + запас); иначе пропуск;
# * метки фаз запуска — в NASTIA_BOOT_FILE (строки «ключ=значение»), обработчик кладёт их
#   в паспорт задачи №1 (`nastia_worker.boot`).
#
# Имена файлов в журнал не печатаются (модели и LoRA — содержимое владельца): только числа.
# Пути и команды — переменными только ради теста backend/tests/test_krea2_nastia_start.py
# (тест гоняет его системным bash 3.2 Мака — без возможностей bash 4+).
BOOT=${NASTIA_BOOT_FILE:-/tmp/nastia_boot.txt}
PY=${NASTIA_PYTHON:-python}
COMFY_MAIN=${NASTIA_COMFY_MAIN:-/comfyui/main.py}
HANDLER=${NASTIA_HANDLER:-/handler.py}
PID_FILE=${NASTIA_COMFY_PID_FILE:-/tmp/comfyui.pid}
MODELS=${NASTIA_COMFY_MODELS:-/comfyui/models}
RESERVE_GB=${NASTIA_PREFETCH_RESERVE_GB:-8}

now() {
  if [ -n "${EPOCHREALTIME:-}" ]; then echo "${EPOCHREALTIME/,/.}"; else perl -MTime::HiRes=time -e 'printf "%.3f\n", time'; fi
}
mark() { echo "$1=$2" >> "$BOOT"; }

[ -n "${NASTIA_T0:-}" ] && mark t0 "$NASTIA_T0"
mark start_sh "$(now)"

# tcmalloc — как в стоке.
TCMALLOC="$(ldconfig -p 2>/dev/null | grep -Po "libtcmalloc.so.\d" 2>/dev/null | head -n 1)"
[ -n "$TCMALLOC" ] && export LD_PRELOAD="${TCMALLOC}"

# Свободная память, КБ: меньшее из MemAvailable и (лимит − занято) cgroup v2.
available_kb() {
  if [ -n "${NASTIA_MEM_AVAILABLE_KB:-}" ]; then echo "$NASTIA_MEM_AVAILABLE_KB"; return; fi
  local avail cg_max cg_cur
  avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo 2>/dev/null)
  avail=${avail:-0}
  cg_max=$(cat /sys/fs/cgroup/memory.max 2>/dev/null)
  cg_cur=$(cat /sys/fs/cgroup/memory.current 2>/dev/null)
  case "$cg_max" in
    ''|max|*[!0-9]*) ;;
    *) if [ -n "$cg_cur" ] && [ $(( (cg_max - cg_cur) / 1024 )) -lt "$avail" ]; then avail=$(( (cg_max - cg_cur) / 1024 )); fi ;;
  esac
  echo "$avail"
}

# Префетч: файлы по ссылкам папок ComfyUI (worker_start.sh уже связал их со снимком).
prefetch() {
  local files=() bytes=0 f size need_kb avail_kb
  for d in diffusion_models checkpoints text_encoders vae; do
    for f in "$MODELS/$d"/*; do
      [ -f "$f" ] || continue
      files+=("$f")
      size=$(wc -c < "$f" 2>/dev/null | tr -d ' ')
      bytes=$((bytes + ${size:-0}))
    done
  done
  if [ ${#files[@]} -eq 0 ]; then mark prefetch skip_empty; return; fi
  avail_kb=$(available_kb)
  need_kb=$(( bytes / 1024 + RESERVE_GB * 1024 * 1024 ))
  if [ "${avail_kb:-0}" -lt "$need_kb" ]; then
    mark prefetch skip_memory
    echo "nastia-start: префетч пропущен — мало памяти ($((avail_kb / 1048576)) ГБ свободно)"
    return
  fi
  mark prefetch_files "${#files[@]}"
  mark prefetch_bytes "$bytes"
  printf '%s\0' "${files[@]}" | xargs -0 -P 2 -n 1 sh -c 'cat "$0" > /dev/null'
  mark prefetch_done "$(now)"
  echo "nastia-start: префетч — файлов ${#files[@]}, $((bytes / 1048576)) МБ"
}

if [ "${NASTIA_PREFETCH:-0}" = "1" ]; then
  prefetch &
fi

# Проверка карты — как в стоке (CUDA + настоящее ядро), но параллельно со стартом ComfyUI.
gpu_check() {
  if [ -n "${NASTIA_GPU_CHECK:-}" ]; then
    $NASTIA_GPU_CHECK
    return $?
  fi
  "$PY" -c "
import torch
torch.cuda.init()
_ = (torch.zeros(8, device='cuda') + 1).sum().item()
torch.cuda.synchronize()
print('OK:', torch.cuda.get_device_name(0))
"
}

# Потоки процессора по квоте контейнера (3 дек, замер видео F1). Хост RunPod видит все свои ядра (120), а контейнеру
# дана квота (12,75 CPU): torch и x264 запускали 120 потоков → ядро Linux тормозило процесс в 65 % отрезков, запись
# mp4 шла 53 с вместо 6–8, RIFE 33 с вместо 2–3 (ролик 5 с — 139 с вместо 47). Квота — cgroup v2 cpu.max или v1
# cfs_quota_us/cfs_period_us; N = квота вниз (не меньше 1). Если N меньше числа ядер — OMP/MKL/OPENBLAS/NUMEXPR = N и
# ComfyUI под taskset на первых N РАЗРЕШЁННЫХ контейнеру ядрах (Cpus_allowed_list, не «с нулевого»); taskset нет —
# только переменные. Нет квоты или она не меньше ядер — ничего не меняется. NASTIA_CPU_LIMIT=0 — выключить.
cpu_quota_n() {
  local q="" p="" f=${NASTIA_CPU_MAX:-/sys/fs/cgroup/cpu.max} n
  if [ -r "$f" ]; then
    read -r q p < "$f"
  else
    q=$(cat "${NASTIA_CFS_QUOTA:-/sys/fs/cgroup/cpu/cpu.cfs_quota_us}" 2>/dev/null)
    p=$(cat "${NASTIA_CFS_PERIOD:-/sys/fs/cgroup/cpu/cpu.cfs_period_us}" 2>/dev/null)
  fi
  case "$q" in ''|*[!0-9]*) return ;; esac
  case "$p" in ''|0|*[!0-9]*) return ;; esac
  n=$((q / p))
  [ "$n" -lt 1 ] && n=1
  echo "$n"
}
first_cpus() {
  local want=$1 list part a b i n=0 out=""
  list=$(awk '/^Cpus_allowed_list:/ {print $2}' "${NASTIA_PROC_STATUS:-/proc/self/status}" 2>/dev/null)
  [ -n "$list" ] || return
  local IFS=,
  for part in $list; do
    case "$part" in *-*) a=${part%-*}; b=${part#*-} ;; *) a=$part; b=$part ;; esac
    i=$a
    while [ "$i" -le "$b" ] && [ "$n" -lt "$want" ]; do
      out="${out:+$out,}$i"
      n=$((n + 1))
      i=$((i + 1))
    done
    [ "$n" -ge "$want" ] && break
  done
  echo "$out"
}
CPU_PREFIX=""
CPU_N=$(cpu_quota_n)
CPU_CORES=${NASTIA_NPROC:-$(nproc 2>/dev/null || echo 0)}
mark cpu "${CPU_N:-max}/${CPU_CORES:-0}"  # всегда — в паспорт задачи №1 (видно, где ограничение было нужно)
if [ "${NASTIA_CPU_LIMIT:-1}" != "0" ] && [ -n "$CPU_N" ] && [ "$CPU_N" -lt "${CPU_CORES:-0}" ]; then
  export OMP_NUM_THREADS=$CPU_N MKL_NUM_THREADS=$CPU_N OPENBLAS_NUM_THREADS=$CPU_N NUMEXPR_NUM_THREADS=$CPU_N
  CPU_LIST=$(first_cpus "$CPU_N")
  if [ -n "$CPU_LIST" ] && command -v taskset >/dev/null 2>&1; then CPU_PREFIX="taskset -c $CPU_LIST"; fi
  mark cpu_limit "$CPU_N/$CPU_CORES"
  echo "nastia-start: потоки процессора — $CPU_N из $CPU_CORES (квота контейнера)${CPU_PREFIX:+, ComfyUI на $CPU_N ядрах}"
fi

echo "nastia-start: запуск ComfyUI"
: "${COMFY_LOG_LEVEL:=DEBUG}"
# Флаги шаблона (NASTIA_COMFY_ARGS) делятся на слова, как в стоке; CPU_PREFIX — taskset или пусто.
# shellcheck disable=SC2086
$CPU_PREFIX "$PY" -u "$COMFY_MAIN" --disable-auto-launch --disable-metadata --verbose "${COMFY_LOG_LEVEL}" --log-stdout ${NASTIA_COMFY_ARGS:-} &
COMFY_PID=$!
echo "$COMFY_PID" > "$PID_FILE"
mark comfy_launch "$(now)"

echo "nastia-start: запуск обработчика"
"$PY" -u "$HANDLER" &
HANDLER_PID=$!
mark handler_launch "$(now)"

(
  if out=$(gpu_check 2>&1); then
    mark gpu_check_ok "$(now)"
    echo "nastia-start: карта — $(echo "$out" | tail -1)"
  else
    mark gpu_check_fail "$(now)"
    echo "nastia-start: карта недоступна или не подходит к torch: $(echo "$out" | tail -1)"
    kill "$COMFY_PID" "$HANDLER_PID" 2>/dev/null
  fi
) &

wait "$HANDLER_PID"
status=$?
grep -q '^gpu_check_fail=' "$BOOT" 2>/dev/null && exit 1
exit $status
