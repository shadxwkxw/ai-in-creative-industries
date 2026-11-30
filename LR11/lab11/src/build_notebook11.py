"""Собирает lab11_v18.ipynb для Google Colab (ЛР 11, вариант 18). Запуск: python src/build_notebook11.py"""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
L7 = (ROOT / "src" / "lab07_lib.py").read_text(encoding="utf-8")
L11 = (ROOT / "src" / "lab11_lib.py").read_text(encoding="utf-8")
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("""
# ЛР 11. Базовая GAN — вариант 18
Набор 3 «диск с шумом» (σ = 0,05) × фактор 6: потеря генератора **ненасыщающая (A) → исходная минимаксная (B)**. Seed 101…105, 1500 шагов, пакет 64.
Гипотезы и допуск записаны в `reports/journal.md` до запуска. **Среда выполнения — CPU (GPU не включать).** Всего 12 обучений ≈ 20–40 минут.
""")
md("## Ячейка 1. Среда (GPU отключается до импорта torch)")
code("""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # библиотека рассчитана на CPU (генераторы случайных чисел на CPU)
os.environ["LAB_THREADS"] = str(os.cpu_count())
import sys, platform, datetime, torch, numpy
print("UTC:", datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
print("python", sys.version.split()[0], "|", platform.platform())
print("torch", torch.__version__, "| numpy", numpy.__version__, "| CPU потоков:", os.cpu_count(), "| CUDA доступна:", torch.cuda.is_available())
assert not torch.cuda.is_available(), "Включена GPU: переключите среду на CPU и перезапустите сеанс"
""")
md("## Ячейка 2. lab07_lib.py и lab11_lib.py (из МУ, без изменений)")
code("%%writefile lab07_lib.py\n" + L7.rstrip("\n"))
code("%%writefile lab11_lib.py\n" + L11.rstrip("\n"))
md("## Ячейка 3. Сверка библиотек (lab07_lib.py — 8679 байт, SHA-256 d84b83a8…; lab11_lib.py — 11802 байт, 88b6083f…)")
code("""
import hashlib, pathlib
for fn, ref in (("lab07_lib.py", "d84b83a8"), ("lab11_lib.py", "88b6083f")):
    b = pathlib.Path(fn).read_bytes().replace(b"\\r\\n", b"\\n")
    h = hashlib.sha256(b).hexdigest()
    print(fn, len(b), "байт (после нормализации \\\\r\\\\n)", h[:16] + "…", "— совпадает с эталоном" if h.startswith(ref) else "— НЕ СОВПАДАЕТ")
""")
md("## Ячейка 4. Вариант 18: что сравниваем; данные")
code("""
import json, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lab07_lib as L7, lab11_lib as L
N = 18
kind, A, B = L.variant_settings(N)
OUT = pathlib.Path("artifacts/v18"); OUT.mkdir(parents=True, exist_ok=True)
print("набор:", kind, "| фактор:", L.FACTORS[(N - 1) % 6])
print("A:", A); print("B:", B)
print("различия A и B:", {k: (A[k], B[k]) for k in A if A[k] != B[k]})
print("шагов у A и B:", A["steps"], B["steps"], "| seed:", list(L.SEEDS), "| устройство:", L.DEVICE, "| потоков:", torch.get_num_threads())
Xtr, Xte = L7.dataset(kind)[0], L7.dataset(kind)[1]
print("обучающих", tuple(Xtr.shape), "| тестовых", tuple(Xte.shape))
def hf_std(x):
    \"\"\"E4: среднее по изображениям СКО остатка x − blur3x3(x) (высокочастотная составляющая).\"\"\"
    xp = F.pad(x, (1, 1, 1, 1), mode="reflect"); r = x - F.avg_pool2d(xp, 3, 1)
    return float(r.flatten(1).std(dim=1).mean())
HF_REAL = hf_std(Xte[:L.N_EVAL])
print("E4: hf_std тестовых сцен =", round(HF_REAL, 4))
def sheet(x, rows, cols, scale=3):
    x = x.permute(0, 2, 3, 1).numpy()
    g = np.concatenate([np.concatenate(list(x[r * cols:(r + 1) * cols]), axis=1) for r in range(rows)], axis=0)
    return Image.fromarray((g * 255).astype("uint8")).resize((cols * 32 * scale, rows * 32 * scale), Image.NEAREST)
sheet(Xte[:32], 4, 8).save(OUT / "data_test32.png")
""")
code("""
from IPython.display import display
print("Тестовые сцены набора «диск с шумом» (32 изображения)"); display(Image.open(OUT / "data_test32.png"))
""")
md("""
## Ячейка 5. Обучение под наблюдением: режимы A и B, seed 101, снимки на шагах 100, 300, 700, 1500
Сохраняются листы 16 образцов на каждом снимке и лист 32 образцов на шаге 1500 (шаг 6 плана), метрики и журнал потерь.
""")
code("""
SEED = 101; STEPS = A["steps"]; SNAPS = (100, 300, 700, STEPS)
OBS = {}; GEN = {}
for name, cfg in (("A", A), ("B", B)):
    snaps = {}
    def cb(step, gen, name=name, snaps=snaps):
        snaps[step] = L.metrics(gen, kind, SEED)
        sheet(L.sample(gen, 16, 7), 2, 8).save(OUT / f"sheet16_{name}_{step}.png")
        if step == STEPS:
            sheet(L.sample(gen, 32, 7), 4, 8).save(OUT / f"sheet32_{name}_{step}.png")
    t0 = time.perf_counter()
    gen, hist = L.train_gan(Xtr[:cfg["n_train"]], cfg, SEED, snapshots=SNAPS, on_snapshot=cb)
    OBS[name] = dict(snaps=snaps, hist=hist, seconds=time.perf_counter() - t0); GEN[name] = gen
    print(name, "готово за", round(OBS[name]["seconds"]), "с", flush=True)
print("\\nрежим|шаг|nn_psnr|coverage|diversity|потеря G|потеря D|D на реальных|D на поддельных (потери — среднее за 100 шагов перед снимком)")
DYN = []
for name in ("A", "B"):
    h = OBS[name]["hist"]
    for st in SNAPS:
        i1, i0 = st // 10, max(0, st // 10 - 10)
        w = lambda k: sum(h[k][i0:i1]) / max(1, len(h[k][i0:i1])); m = OBS[name]["snaps"][st]
        line = f"{name}|{st}|nn={m['nn_psnr']:.2f}|cv={m['coverage']:.3f}|dv={m['diversity']:.3f}|lg={w('lg'):.3f}|ld={w('ld'):.3f}|dr={w('d_real'):.3f}|df={w('d_fake'):.3f}"
        DYN.append(line); print(line)
open(OUT / "dynamics_v18.txt", "w", encoding="utf-8").write("\\n".join(DYN) + "\\n")
for name in ("A", "B"):
    print(f"E4 hf_std образцов {name} (seed 101, шаг 1500):", round(hf_std(L.sample(GEN[name], L.N_EVAL, 1000 + SEED)), 4), "| тестовых:", round(HF_REAL, 4))
""")
md("## Ячейка 6. Листы образцов по шагам и графики потерь")
code("""
fig, ax = plt.subplots(4, 2, figsize=(10, 8.4))
for j, name in enumerate(("A", "B")):
    for i, st in enumerate(SNAPS):
        ax[i, j].imshow(Image.open(OUT / f"sheet16_{name}_{st}.png")); ax[i, j].set_title(f"{name}, шаг {st}", fontsize=9); ax[i, j].axis("off")
plt.tight_layout(); plt.savefig(OUT / "samples_by_step_v18.png", dpi=110); plt.close()
def smooth(v, k=10): v = np.array(v); return np.convolve(v, np.ones(k) / k, mode="valid")
fig, ax = plt.subplots(2, 2, figsize=(11, 7)); x = lambda v: (np.arange(len(v)) + 5) * 10
for a_, key, ttl in ((ax[0, 0], "lg", "потеря генератора (A: −log D(G(z)); B: log(1 − D(G(z))))"), (ax[0, 1], "ld", "потеря дискриминатора"),
                     (ax[1, 0], "d_real", "D на реальных (среднее σ(логита))"), (ax[1, 1], "d_fake", "D на поддельных")):
    for name, col in (("A", "tab:blue"), ("B", "tab:red")):
        v = smooth(OBS[name]["hist"][key]); a_.plot(np.arange(len(v)) * 10 + 50, v, label=f"режим {name}", color=col)
    a_.set_title(ttl, fontsize=9); a_.set_xlabel("шаг"); a_.grid(alpha=.3); a_.legend()
plt.tight_layout(); plt.savefig(OUT / "loss_curves_v18.png", dpi=110); plt.close()
from IPython.display import display
display(Image.open(OUT / "samples_by_step_v18.png")); display(Image.open(OUT / "loss_curves_v18.png"))
display(Image.open(OUT / "sheet32_A_1500.png")); display(Image.open(OUT / "sheet32_B_1500.png"))
json.dump({k: dict(snaps={str(s): m for s, m in v["snaps"].items()}, hist=v["hist"], seconds=v["seconds"]) for k, v in OBS.items()}, open(OUT / "observed_v18.json", "w"))
""")
md("""
## Ячейка 7. Серия: 5 seed × 2 режима = 10 обучений (возобновляемая)
Каждое обучение дописывается в `artifacts/v18/store_v18.jsonl`; при повторном запуске готовые пропускаются.
""")
code("""
STORE = OUT / "store_v18.jsonl"; store = {}
if STORE.exists():
    for line in open(STORE, encoding="utf-8"):
        if line.strip(): r = json.loads(line); store[r["key"]] = r["m"]
key = lambda cfg, seed: json.dumps([kind, sorted(cfg.items()), seed])
def get(cfg, seed):
    k = key(cfg, seed)
    if k not in store:
        m, G, _ = L.run(kind, cfg, seed)
        m["hf_std"] = hf_std(L.sample(G, L.N_EVAL, 1000 + seed))
        store[k] = m; open(STORE, "a", encoding="utf-8").write(json.dumps(dict(key=k, m=m)) + "\\n")
        print(f"seed {seed} loss={cfg['loss']}: nn={m['nn_psnr']:.2f} cv={m['coverage']:.3f} dv={m['diversity']:.3f} hf={m['hf_std']:.4f} {m['seconds']:.0f} с", flush=True)
    return store[k]
for s in L.SEEDS:
    get(A, s); get(B, s)
print("серия готова:", len(store), "обучений")
""")
md("## Ячейка 8. Таблица метрик, признак 2s, допуск; значения по seed; воспроизводимость")
code("""
M4 = ("nn_psnr", "coverage", "diversity", "seconds", "hf_std")
Am = {m: [store[key(A, s)][m] for s in L.SEEDS] for m in M4}; Bm = {m: [store[key(B, s)][m] for s in L.SEEDS] for m in M4}
ROWS = L.summarize(Am, Bm)
TOL = {"nn_psnr": 0.5, "coverage": 0.10, "diversity": 0.05}
def cls(m, d, sig):
    if m not in TOL: return "—"
    pr = abs(d) > TOL[m]
    return "значимо по 2s и важно на практике" if sig and pr else "значимо по 2s" if sig else "важно на практике (2s не превышено)" if pr else "ни то ни другое"
TABLE = []
print(f"{'метрика':10s} {'A':>9s} {'s':>8s} {'B':>9s} {'Δ':>9s} {'|Δ|/s':>6s}  2s   класс")
for m, a, s, b, d, q, sig in ROWS:
    nd = 4 if m == "hf_std" else (2 if m in ("nn_psnr", "seconds") else 3)
    TABLE.append(dict(metric=m, A=a, s=s, B=b, d=d, ratio=q, sig2s=sig, cls=cls(m, d, sig)))
    print(f"{m:10s} {a:9.{nd}f} {s:8.{nd}f} {b:9.{nd}f} {d:+9.{nd}f} {q:6.1f}  {'да ' if sig else 'нет'}  {cls(m, d, sig)}")
print("\\nпо seed:", list(L.SEEDS))
for m in ("nn_psnr", "coverage", "diversity", "hf_std"):
    df = [b - a for a, b in zip(Am[m], Bm[m])]; nd = 4 if m == "hf_std" else 3
    print(m); print("  A    ", *[f"{x:8.{nd}f}" for x in Am[m]]); print("  B    ", *[f"{x:8.{nd}f}" for x in Bm[m]]); print("  B − A", *[f"{x:+8.{nd}f}" for x in df], f"| Δ>0 на {sum(x > 0 for x in df)} из 5")
print("\\nE2 воспроизводимость (seed 101: шаг 1500 в обучении под наблюдением − серия):")
for name, cfg in (("A", A), ("B", B)):
    o, sr = OBS[name]["snaps"][STEPS], store[key(cfg, 101)]
    print(" ", name, {m: round(o[m] - sr[m], 5) for m in ("nn_psnr", "coverage", "diversity")})
print("\\nE4: hf_std тестовых сцен =", round(HF_REAL, 4), "| A:", round(float(np.mean(Am['hf_std'])), 4), "| B:", round(float(np.mean(Bm['hf_std'])), 4))
json.dump(dict(variant=N, kind=kind, A=A, B=B, table=TABLE, A_by_seed=Am, B_by_seed=Bm, hf_real=HF_REAL, torch=torch.__version__), open(OUT / "summary_v18.json", "w"), ensure_ascii=False, indent=1)
""")
md("## Ячейка 9. Упаковка артефактов")
code("""
import shutil
from google.colab import files
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M")
shutil.make_archive(f"lab11_v18_artifacts_{stamp}", "zip", OUT)
files.download(f"lab11_v18_artifacts_{stamp}.zip")
""")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(ROOT / "notebook" / "lab11_v18.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok", len(cells), "ячеек")
